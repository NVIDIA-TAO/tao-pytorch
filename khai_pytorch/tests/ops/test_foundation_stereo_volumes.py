"""The cost volumes of the stereo packs."""

import io

import pytest

torch = pytest.importorskip("torch")

from khai_pytorch.ops.models.foundation_stereo.model.foundation_stereo.utils import build_concat_volume  # noqa: E402


@pytest.mark.parametrize("max_disparity", [1, 4, 7, 9])      # below, at and above the width
def test_the_concat_volume_pairs_each_pixel_with_the_one_a_disparity_to_its_left(max_disparity):
    left, right = torch.randn(2, 3, 5, 7), torch.randn(2, 3, 5, 7)
    volume = build_concat_volume(left, right, max_disparity)
    assert volume.shape == (2, 6, max_disparity, 5, 7)
    for disparity in range(max_disparity):
        assert torch.equal(volume[:, :3, disparity], left)
        for x in range(7):
            expected = right[..., x - disparity] if x >= disparity else torch.zeros(2, 3, 5)
            assert torch.equal(volume[:, 3:, disparity, :, x], expected)


def test_the_concat_volume_exports_without_in_place_writes():
    onnx = pytest.importorskip("onnx")

    class Volume(torch.nn.Module):
        def forward(self, left, right):
            return build_concat_volume(left, right, 4)

    file = io.BytesIO()
    torch.onnx.export(Volume(), (torch.randn(1, 3, 5, 7), torch.randn(1, 3, 5, 7)), file, dynamo=False)
    operators = {node.op_type for node in onnx.load_from_string(file.getvalue()).graph.node}
    assert "ScatterND" not in operators
