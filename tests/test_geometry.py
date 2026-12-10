import unittest

from hardbox import Box
from hardbox.geometry import intersection_area, iou


class GeometryTests(unittest.TestCase):
    def test_iou_is_one_for_identical_boxes(self) -> None:
        box = Box(1, 2, 11, 22)
        self.assertEqual(iou(box, box), 1.0)

    def test_iou_handles_disjoint_and_degenerate_boxes(self) -> None:
        first = Box(0, 0, 10, 10)
        second = Box(20, 20, 30, 30)
        self.assertEqual(iou(first, second), 0.0)
        degenerate = Box(50, 50, 50, 50)
        self.assertEqual(intersection_area(first, degenerate), 0.0)
        self.assertEqual(iou(first, degenerate), 0.0)

    def test_known_iou_value(self) -> None:
        first = Box(0, 0, 10, 10)
        second = Box(0, 0, 10, 4)
        self.assertAlmostEqual(iou(first, second), 0.4)

    def test_invalid_boxes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Box(1, 0, 0, 1)
        with self.assertRaises(ValueError):
            Box(0, 1, 1, 0)
        with self.assertRaises(ValueError):
            Box(float("nan"), 0, 1, 1)


if __name__ == "__main__":
    unittest.main()
