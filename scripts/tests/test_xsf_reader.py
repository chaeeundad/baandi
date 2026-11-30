"""Independent XSF reader for BAANDI subspace functions (R4A-PROJECTORS).

Written from the public XSF format description (XCrySDen documentation:
CRYSTAL / PRIMVEC / PRIMCOORD sections, BEGIN_BLOCK_DATAGRID_3D with one or
more BEGIN_DATAGRID_3D_<name> grids: point counts, origin, three spanning
vectors, then values with the first index fastest). Standard library only;
it shares no code with the Rust writer.

Usage:
  python3 -I scripts/tests/test_xsf_reader.py            # unit tests
  python3 -I scripts/tests/test_xsf_reader.py --check F  # JSON summary of F

The summary integrates sum(re^2 + im^2) dV over the grid points, with
dV = |det(span)| / ((n1 - 1)(n2 - 1)(n3 - 1)) in Angstrom^3 (general grid:
n points span the vector, so the spacing is span / (n - 1)).
"""
import json
import math
import pathlib
import sys
import tempfile
import unittest


def _floats(line, count, what):
    parts = line.split()
    if len(parts) != count:
        raise ValueError(f"{what}: expected {count} numbers, got {line!r}")
    out = [float(p) for p in parts]
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{what}: non-finite value")
    return out


def read_xsf(path):
    lines = [l.strip() for l in pathlib.Path(path).read_text().splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    pos = 0

    def take():
        nonlocal pos
        if pos >= len(lines):
            raise ValueError("unexpected end of file")
        pos += 1
        return lines[pos - 1]

    result = {"primvec": None, "atoms": [], "grids": {}}
    while pos < len(lines):
        key = take().upper()
        if key == "CRYSTAL":
            continue
        if key == "PRIMVEC":
            result["primvec"] = [_floats(take(), 3, "PRIMVEC") for _ in range(3)]
        elif key == "PRIMCOORD":
            head = take().split()
            if len(head) != 2:
                raise ValueError("PRIMCOORD: expected 'natoms 1'")
            nat = int(head[0])
            if nat < 0 or int(head[1]) != 1:
                raise ValueError("PRIMCOORD: bad atom count or multiplicity")
            for _ in range(nat):
                parts = take().split()
                if len(parts) < 4:
                    raise ValueError("PRIMCOORD: atom line needs Z x y z")
                z = int(parts[0])
                if not 0 <= z <= 118:
                    raise ValueError("PRIMCOORD: atomic number out of range")
                result["atoms"].append({"z": z, "position": [float(x) for x in parts[1:4]]})
        elif key == "BEGIN_BLOCK_DATAGRID_3D":
            result["block"] = take()
            while True:
                line = take()
                if line.upper() == "END_BLOCK_DATAGRID_3D":
                    break
                if not line.upper().startswith("BEGIN_DATAGRID_3D_"):
                    raise ValueError(f"expected BEGIN_DATAGRID_3D_<name>, got {line!r}")
                name = line[len("BEGIN_DATAGRID_3D_"):]
                counts = [int(x) for x in take().split()]
                if len(counts) != 3 or min(counts) < 2:
                    raise ValueError("DATAGRID_3D: need three point counts >= 2")
                origin = _floats(take(), 3, "origin")
                spans = [_floats(take(), 3, "span") for _ in range(3)]
                total = counts[0] * counts[1] * counts[2]
                values = []
                while True:
                    line = take()
                    if line.upper() == "END_DATAGRID_3D":
                        break
                    values.extend(float(x) for x in line.split())
                if len(values) != total or not all(math.isfinite(v) for v in values):
                    raise ValueError(f"DATAGRID_3D_{name}: {len(values)} values, expected {total}")
                if name in result["grids"]:
                    raise ValueError(f"duplicate grid {name}")
                result["grids"][name] = {
                    "points": counts, "origin": origin, "spans": spans, "values": values,
                }
        else:
            raise ValueError(f"unknown XSF section {key!r}")
    if result["primvec"] is None:
        raise ValueError("missing PRIMVEC")
    return result


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def summary(path):
    x = read_xsf(path)
    re, im = x["grids"].get("real"), x["grids"].get("imaginary")
    if re is None or im is None:
        raise ValueError("need DATAGRID_3D_real and DATAGRID_3D_imaginary")
    if re["points"] != im["points"] or re["spans"] != im["spans"] or re["origin"] != im["origin"]:
        raise ValueError("real and imaginary grids differ in geometry")
    n = re["points"]
    dv = abs(det3(re["spans"])) / ((n[0] - 1) * (n[1] - 1) * (n[2] - 1))
    integral = sum(a * a + b * b for a, b in zip(re["values"], im["values"])) * dv
    # Centroid of |f|^2 (first index fastest): point (i, j, k) sits at
    # origin + i/(n1-1) span1 + j/(n2-1) span2 + k/(n3-1) span3.
    centroid = [0.0, 0.0, 0.0]
    weight = 0.0
    idx = 0
    for k in range(n[2]):
        for j in range(n[1]):
            for i in range(n[0]):
                w = re["values"][idx] ** 2 + im["values"][idx] ** 2
                idx += 1
                f = (i / (n[0] - 1), j / (n[1] - 1), k / (n[2] - 1))
                for c in range(3):
                    centroid[c] += w * (re["origin"][c] + sum(f[a] * re["spans"][a][c] for a in range(3)))
                weight += w
    return {
        "points": n,
        "atoms": len(x["atoms"]),
        "primvec_ang": x["primvec"],
        "volume_element_ang3": dv,
        "integral_abs2_ang3": integral,
        "centroid_ang": [c / weight for c in centroid] if weight > 0 else None,
    }


FIXTURE = """# comment
CRYSTAL
PRIMVEC
2.0 0.0 0.0
0.5 2.0 0.0
0.0 0.0 3.0
PRIMCOORD
1 1
14 0.1 0.2 0.3
BEGIN_BLOCK_DATAGRID_3D
f
BEGIN_DATAGRID_3D_real
2 2 3
0.0 0.0 0.0
1.0 0.0 0.0
0.25 1.0 0.0
0.0 0.0 2.0
1 0 0 0 0 0
0 0 0 0 0 0
END_DATAGRID_3D
BEGIN_DATAGRID_3D_imaginary
2 2 3
0.0 0.0 0.0
1.0 0.0 0.0
0.25 1.0 0.0
0.0 0.0 2.0
0 0 0 0 0 0
0 0 0 0 0 2
END_DATAGRID_3D
END_BLOCK_DATAGRID_3D
"""


class XsfReaderTests(unittest.TestCase):
    def write(self, text):
        directory = tempfile.mkdtemp()
        path = pathlib.Path(directory) / "f.xsf"
        path.write_text(text)
        return path

    def test_fixture(self):
        s = summary(self.write(FIXTURE))
        self.assertEqual(s["points"], [2, 2, 3])
        self.assertEqual(s["atoms"], 1)
        # det(spans) = 1 * 1 * 2 = 2; dV = 2 / (1 * 1 * 2) = 1; |f|^2 sum = 1 + 4.
        self.assertAlmostEqual(s["volume_element_ang3"], 1.0)
        self.assertAlmostEqual(s["integral_abs2_ang3"], 5.0)
        # Weight 1 at the origin, weight 4 at the last point (origin + all spans).
        last = [1.0 + 0.25, 1.0, 2.0]
        for c in range(3):
            self.assertAlmostEqual(s["centroid_ang"][c], 4.0 * last[c] / 5.0)

    def test_reject_malformed(self):
        bad = [
            FIXTURE.replace("1 0 0 0 0 0\n", "1 0 0 0 0\n", 1),
            FIXTURE.replace("2 2 3", "1 2 3", 1),
            FIXTURE.replace("14 0.1", "119 0.1"),
            FIXTURE.replace("BEGIN_DATAGRID_3D_imaginary", "BEGIN_DATAGRID_3D_real"),
            FIXTURE.replace("0 0 0 0 0 2", "0 0 0 0 0 nan"),
            FIXTURE.replace("END_BLOCK_DATAGRID_3D\n", ""),
        ]
        for text in bad:
            with self.subTest(text=text[:40]), self.assertRaises(ValueError):
                summary(self.write(text))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        print(json.dumps(summary(sys.argv[2])))
        sys.exit(0)
    unittest.main()
