from pathlib import Path
import os


def get_paths(project, data_root=None, workspace=None):
    data_root = Path(
        data_root
        or os.environ.get("DEXOMICS_DATA", "~/DExOmics_data")
    ).expanduser().resolve()

    workspace = Path(
        workspace
        or os.environ.get(
            "PANCANCER_WORKSPACE",
            data_root / "pancancer"
        )
    ).expanduser().resolve()

    pancan_data = data_root / "data" / "pancan_data"

    paths = {
        # inputs
        "expression":
            pancan_data / "transcriptome" / f"{project}_expid.txt",

        "rna_features":
            pancan_data / "rna_features",

        "promoter_features":
            pancan_data / "promoter_features",

        # runtime config
        "params":
            workspace / "data" / "modeling" /
            f"{project}_params.json",

        "train_split":
            workspace / "data" / "modeling" /
            f"{project}_train.csv",

        "val_split":
            workspace / "data" / "modeling" /
            f"{project}_val.csv",

        "test_split":
            workspace / "data" / "modeling" /
            f"{project}_test.csv",

        # outputs
        "model":
            workspace / f"{project}_model",

        "metrics":
            workspace / f"test_metrics_{project}",

        "plots":
            workspace / "plots",

        "results":
            workspace / "results",

        "workspace":
            workspace,

        "data_root":
            data_root,
    }

    return paths