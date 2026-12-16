from diffusionserve.cli import dispatch, parser


def test_cli(tmp_path):
    f = tmp_path / "out"
    args = parser().parse_args(
        ["trace", "--model", "synthetic", "--prompt", "Hi", "--out", str(f)]
    )
    assert dispatch(args)["status"] == "COMPLETED" and f.exists()
    assert (
        dispatch(
            parser().parse_args(
                ["models", "inspect", "--model", "configs/models/tiny-a2d-mdlm.yaml"]
            )
        )["attention"]
        == "bidirectional"
    )
