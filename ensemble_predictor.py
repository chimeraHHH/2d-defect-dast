"""Inference for the eight checkpoints selected for the v5.1 ensemble."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_numbers

from scripts.multi_source_v4 import SOURCES, MultiHeadCrystalTransformer
from src.dataset import DEFECT_TYPE_MAP, collate_fn, graph_sample_to_item, imp2d_defect_mask
from src.features import build_atom_feature_table
from src.graph import build_graph
from src.models import CrystalTransformerV2


# Order reproduced by scripts/analyze_innovations.py from the saved test predictions.
V51_MEMBERS = (
    "v4_moe",
    "v2_gated_pooling_s43",
    "multi_source_v4_deep_s42",
    "v14_jk",
    "v6_physics",
    "v3_deftype",
    "multi_source_v4_s42",
    "v2_logtarget",
)


@dataclass
class EnsembleMember:
    model: torch.nn.Module
    mean: float
    std: float
    transform: str
    multi_source: bool

    def predict(self, batch):
        output = self.model(batch)
        if isinstance(output, tuple):
            output = output[0]
        output = output * self.std + self.mean
        if self.transform == "log":
            output = torch.sign(output) * torch.expm1(output.abs())
        return output


class FormationEnergyEnsemble:
    name = "v5.1"

    @staticmethod
    def has_weights(project_dir):
        root = Path(project_dir)
        return (
            (root / "data" / "atom_features_ref.pth").is_file()
            and (root / "data" / "ct_uae_mt3_embeddings.pt").is_file()
            and all((root / "results" / name / "best.pt").is_file() for name in V51_MEMBERS)
        )

    def __init__(self, project_dir, device=None):
        project_dir = Path(project_dir).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.features = torch.load(
            project_dir / "data" / "atom_features_ref.pth", map_location="cpu", weights_only=True
        )
        self.multi_source_features = build_atom_feature_table()
        self.members = tuple(self._load_member(project_dir, name) for name in V51_MEMBERS)

    def _load_member(self, project_dir, name):
        path = project_dir / "results" / name / "best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        kwargs = dict(checkpoint["config"]["model_kwargs"])
        if kwargs.get("ct_uae_path"):
            # Training checkpoints may contain absolute paths from another machine.
            kwargs["ct_uae_path"] = str(project_dir / "data" / "ct_uae_mt3_embeddings.pt")

        multi_source = "src_means" in checkpoint
        if multi_source:
            model = MultiHeadCrystalTransformer(n_sources=len(SOURCES), **kwargs)
        else:
            model = CrystalTransformerV2(**kwargs)
        model.load_state_dict(checkpoint["model"])

        normalizer = checkpoint["normalizer"]
        transform = normalizer.get("transform", "none")
        if transform not in ("none", "log"):
            raise ValueError(f"Unsupported target transform in {path}: {transform}")
        return EnsembleMember(
            model.to(self.device).eval(),
            float(normalizer["mean"]),
            float(normalizer["std"]),
            transform,
            multi_source,
        )

    def predict(self, structure, *, defect_type=None, dopant=None, defect_mask=None):
        if not len(structure):
            raise ValueError("结构中没有原子")
        metadata = structure.info
        defect_type = defect_type or metadata.get("defecttype") or metadata.get("defect_type")
        if defect_type and defect_type not in DEFECT_TYPE_MAP:
            raise ValueError(f"不支持的缺陷类型：{defect_type}")
        dopant = (dopant if dopant is not None else metadata.get("dopant") or "").strip()
        if dopant and atomic_numbers.get(dopant) not in structure.numbers:
            raise ValueError(f"结构中找不到掺杂元素：{dopant}")

        sample = build_graph(structure)
        sample["target"] = 0.0
        sample["metadata"] = {"defecttype": defect_type, "dopant": dopant}
        if defect_mask is None:
            defect_mask = structure.arrays.get("defect_mask")
        if defect_mask is not None:
            mask = np.asarray(defect_mask)
            if mask.shape != sample["numbers"].shape or not np.isin(mask, [0, 1]).all():
                raise ValueError("defect_mask 必须为每个原子提供一个 0 或 1")
            sample["defect_mask"] = mask.astype(np.int64)
        prediction = self._predict_members([sample]).mean()
        if not torch.isfinite(prediction):
            raise ValueError("模型未返回有限的形成能")
        return prediction.item()

    @torch.inference_mode()
    def _predict_members(self, samples):
        items = []
        for sample in samples:
            numbers = sample["numbers"]
            mask = sample.get("defect_mask")
            if mask is None:
                mask = imp2d_defect_mask(numbers, sample.get("metadata", {}).get("dopant", ""))
            items.append(graph_sample_to_item({**sample, "defect_mask": mask}, self.features[numbers]))

        batch = collate_fn(items)
        # The older multi-source members trained with z-score features and used
        # a zero defect mask when the input graph carried no explicit mask.
        multi_batch = {
            **batch,
            "x": self.multi_source_features[batch["atomic_numbers"]],
            "defect_mask": torch.zeros_like(batch["defect_mask"]),
            "source_id": torch.full_like(batch["num_atoms"], SOURCES.index("IMP2D")),
        }
        for i, sample in enumerate(samples):
            if "defect_mask" in sample:
                multi_batch["defect_mask"][i, :len(sample["numbers"])] = items[i]["defect_mask"]
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        multi_batch = {
            **batch,
            **{k: multi_batch[k].to(self.device) for k in ("x", "defect_mask", "source_id")},
        }
        return torch.stack([
            member.predict(multi_batch if member.multi_source else batch)
            for member in self.members
        ])
