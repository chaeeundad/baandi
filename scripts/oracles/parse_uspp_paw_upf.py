"""Independent UPF v2 USPP/PAW reader (USPP-S1, design 2 and 11.1 item 2).

Plain Python, stdlib only (xml.etree, math, hashlib); no BAANDI code. Written
from the published UPF v2.0.1 format description and the USPP/PAW papers only.
It reads ultrasoft (USPP) and PAW files, applies the same documented
conventions as BAANDI's reader, and prints every array and derived scalar so
that `crates/dft-upf/tests/uspp_paw_parser.rs` can compare them (cap 1e-14
relative to the array's largest magnitude).

Conventions (stated, not inferred from any code):
- energies Ry -> Ha (x 0.5): PP_LOCAL, PP_DIJ, PP_AE_VLOC, PP_PAW/@core_energy;
- Q_ij^L(r) is r^2-weighted (Bohr^-1): q_ij = int Q_ij^0 dr;
- q_with_l = "T": PP_QIJL.i.j.L (1-based i <= j); "F": PP_QIJ.i.j copied into
  every allowed L = |l_i-l_j|..l_i+l_j step 2;
- nqf > 0: for r < r_inner[L], Q_ij^L(r) = r^(L+2) sum_k c_k r^(2k), with
  PP_QFCOEF flat index k + nqf*(L + nqlc*(i + np*j)) (Fortran order of
  qfcoef(nqf, nqlc, np, np)); Horner in r^2, highest k first, then times
  r^(L+2) by repeated multiplication (same IEEE operation order as BAANDI);
- radial integrals: composite Simpson in the mesh index, f_i = g(r_i) rab_i,
  final 3/8 panel for an even point count (BAANDI's documented rule);
- PAW: r_aug = cutoff_r, or r(cutoff_r_index) (one-based) when cutoff_r < 0
  (ld1 sentinel); tail radius r_t = max(r_aug, largest PP_BETA
  ultrasoft_cutoff_radius); tail defect max |AE_i - PS_i| for r > r_t; charge
  identity int (AE_i AE_j - PS_i PS_j) dr over the mesh points up to the first
  one at or beyond r_t, vs q_ij for l_i = l_j;
  ae_core_charge = 4 pi int r^2 n_c^AE dr (PP_AE_NLCC is a density).

Usage:
  python3 -I scripts/oracles/parse_uspp_paw_upf.py FILE
UPF v1 (NC/US, no <UPF> root) is read through an equivalent v2 document;
GIPAW reconstruction data of USPP/PAW files is ignored and reported as
`gipaw_data_ignored 1`; PP_INFO (with PP_INPUTFILE) is opaque free text.
Exit status: 0 parsed, 2 named rejection (`status rejected <code> ...`),
3 invalid file (`status invalid ...`). First output line is `sha256 <hex>`.
"""
import bisect
import hashlib
import math
import re
import sys
import xml.etree.ElementTree as ET

Q_TOL = 1e-5      # above: recorded warning (owner decision 2026-12-01, option A)
Q_CORRUPT = 1e-3  # above (or non-finite): corrupt-file rejection
TAIL_TOL = 1e-5
CHARGE_TOL = 1e-4
SYM_TOL = 1e-12


class Rejected(Exception):
    def __init__(self, code, detail=""):
        super().__init__(f"{code} {detail}")
        self.code = code


class Invalid(Exception):
    pass


def boolean(value, default=False):
    if value is None:
        return default
    v = value.strip().lower()
    if v in ("t", ".t.", "true", ".true.", "1"):
        return True
    if v in ("f", ".f.", "false", ".false.", "0"):
        return False
    raise Invalid(f"invalid boolean {value!r}")


def numbers(el):
    text = el.text or ""
    for child in el:  # numeric sections have no children; tails would be data
        text += child.tail or ""
    out = [float(t.replace("d", "e").replace("D", "e")) for t in text.split()]
    if any(not math.isfinite(v) for v in out):
        raise Invalid(f"{el.tag}: non-finite sample")
    size = el.get("size")
    if size is not None and int(size) != len(out):
        raise Invalid(f"{el.tag}: size attribute mismatch")
    return out


def simpson(values, rab, n=None):
    n = len(values) if n is None else n
    f = [values[i] * rab[i] for i in range(n)]
    if n < 2:
        return 0.0
    if n == 2:
        return (f[0] + f[1]) * 0.5
    last = n - 4 if n % 2 == 0 else n - 1
    terms = [(f[i] + 4.0 * f[i + 1] + f[i + 2]) / 3.0 for i in range(0, last, 2)]
    if n % 2 == 0:
        terms.append(3.0 * (f[last] + 3.0 * f[last + 1] + 3.0 * f[last + 2] + f[last + 3]) / 8.0)
    return math.fsum(terms)


def allowed(li, lj):
    return list(range(abs(li - lj), li + lj + 1, 2))


def only(parent, tag, required=True):
    found = [c for c in parent if c.tag == tag]
    if len(found) > 1:
        raise Invalid(f"duplicate {tag}")
    if not found:
        if required:
            raise Invalid(f"missing {tag}")
        return None
    return found[0]


def is_v1(text):
    head = re.sub(r"^(<\?.*?\?>\s*|<!--.*?-->\s*)*", "", text.lstrip(), flags=re.S)
    return head.startswith("<PP_INFO>") or head.startswith("<PP_HEADER>")


def v1_sections(text):
    """Top-level <PP_X> ... </PP_X> blocks of a UPF v1 file, in order."""
    out = []
    rest = re.sub(r"<\?.*?\?>|<!--.*?-->", "", text, flags=re.S)
    pos = 0
    while True:
        m = re.compile(r"\s*<([A-Za-z_][A-Za-z0-9_.]*)[^>]*>").match(rest, pos)
        if not m:
            if rest[pos:].strip():
                raise Invalid("UPF v1: text outside a section")
            return out
        name = m.group(1)
        end = rest.find(f"</{name}>", m.end())
        if end < 0:
            raise Invalid(f"UPF v1: unterminated {name}")
        out.append((name, rest[m.end():end]))
        pos = end + len(name) + 3


def v1_blocks(text, tag):
    return re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.S)


class Cursor:
    """Header lines read by their first k tokens; arrays as token streams."""

    def __init__(self, text):
        self.lines = [l for l in text.splitlines() if l.strip()]
        self.at = 0

    def line(self):
        if self.at >= len(self.lines):
            raise Invalid("UPF v1: section ends early")
        self.at += 1
        return self.lines[self.at - 1]

    def head(self, k):
        t = self.line().split()
        if len(t) < k:
            raise Invalid("UPF v1: short line")
        return t[:k]

    def array(self, n):
        out = []
        while len(out) < n:
            for t in self.line().split():
                float(t.replace("d", "e").replace("D", "e"))
                out.append(t)
        if len(out) != n:
            raise Invalid("UPF v1: array line runs past the count")
        return out

    def expect(self, tag):
        if self.line().strip() != tag:
            raise Invalid(f"UPF v1: expected {tag}")

    def rest(self):
        out = [t for l in self.lines[self.at:] for t in l.split()]
        self.at = len(self.lines)
        return out


def v1_to_v2(text):
    """Independent reading of the published UPF v1 layout into a v2 document."""
    if "<PP_ADDINFO>" in text:
        raise Rejected("spin_orbit")
    secs = {}
    gipaw = False
    for name, body in v1_sections(text):
        if name in ("PP_INFO", "PP_HEADER", "PP_MESH", "PP_NLCC", "PP_LOCAL", "PP_NONLOCAL", "PP_PSWFC", "PP_RHOATOM"):
            if name in secs:
                raise Invalid(f"duplicate {name}")
            secs[name] = body
        elif name == "PP_ADDINFO":
            raise Rejected("spin_orbit")
        elif name.startswith("PP_GIPAW"):
            gipaw = True
        else:
            raise Rejected("section", name)
    h = Cursor(secs["PP_HEADER"])
    h.head(1)
    element = h.head(1)[0]
    kind = h.head(1)[0].upper()
    if kind not in ("NC", "US", "USPP"):
        raise Rejected("section", f"UPF v1 type {kind}")
    us = kind != "NC"
    nlcc = boolean(h.head(1)[0])
    functional = h.line()[:20].strip()
    zval, etot = h.head(1)[0], h.head(1)[0]
    ecutwfc, ecutrho = h.head(2)
    lmax, mesh = int(h.head(1)[0]), int(h.head(1)[0])
    nwfc, nbeta = (int(v) for v in h.head(2))
    if lmax < 0:
        if lmax != -1 or nbeta != 0:
            raise Invalid("UPF v1 lmax")
        lmax = 0  # local-only dataset
    mesh_txt = secs["PP_MESH"]
    r = Cursor(v1_blocks(mesh_txt, "PP_R")[0]).array(mesh)
    rab = Cursor(v1_blocks(mesh_txt, "PP_RAB")[0]).array(mesh)
    local = Cursor(secs["PP_LOCAL"]).array(mesh)
    nl = secs.get("PP_NONLOCAL", "")
    betas, ls = [], []
    for k, b in enumerate(v1_blocks(nl, "PP_BETA")):
        c = Cursor(b)
        idx, l = (int(v) for v in c.head(2))
        if idx != k + 1:
            raise Invalid("UPF v1 PP_BETA order")
        kk = int(c.head(1)[0])
        vals = c.array(kk)
        extra = c.rest()
        attrs = ""
        if len(extra) > 2:
            raise Invalid("UPF v1 PP_BETA trailing data")
        if extra:
            attrs = f' cutoff_radius="{extra[0]}"'
        if len(extra) == 2:
            attrs += f' ultrasoft_cutoff_radius="{extra[1]}"'
        ls.append(l)
        betas.append(f'<PP_BETA.{k + 1} index="{k + 1}" angular_momentum="{l}" cutoff_radius_index="{kk}"{attrs}>{" ".join(vals)}</PP_BETA.{k + 1}>')
    if len(betas) != nbeta:
        raise Invalid("UPF v1 beta count")
    dij = ["0"] * (nbeta * nbeta)
    for b in v1_blocks(nl, "PP_DIJ"):
        c = Cursor(b)
        for _ in range(int(c.head(1)[0])):
            i, j, d = c.head(3)
            i, j = int(i) - 1, int(j) - 1
            dij[i * nbeta + j] = dij[j * nbeta + i] = d
    aug = ""
    if us:
        nqlc = 2 * lmax + 1
        c = Cursor(v1_blocks(nl, "PP_QIJ")[0].replace("<PP_RINNER>", "\n<PP_RINNER>\n")
                   .replace("</PP_RINNER>", "\n</PP_RINNER>\n").replace("<PP_QFCOEF>", "\n<PP_QFCOEF>\n")
                   .replace("</PP_QFCOEF>", "\n</PP_QFCOEF>\n"))
        nqf = int(c.head(1)[0])
        rin = ["0"] * nqlc
        if nqf > 0:
            c.expect("<PP_RINNER>")
            for _ in range(nqlc):
                i, v = c.head(2)
                rin[int(i) - 1] = v
            c.expect("</PP_RINNER>")
        q = ["0"] * (nbeta * nbeta)
        qf = ["0"] * (nqf * nqlc * nbeta * nbeta)
        qij = []
        for i in range(nbeta):
            for j in range(i, nbeta):
                a, b, _ = c.head(3)
                if (int(a), int(b)) != (i + 1, j + 1):
                    raise Invalid("UPF v1 PP_QIJ order")
                q[i * nbeta + j] = q[j * nbeta + i] = c.head(1)[0]
                qij.append(f"<PP_QIJ.{i + 1}.{j + 1}>{' '.join(c.array(mesh))}</PP_QIJ.{i + 1}.{j + 1}>")
                if nqf > 0:
                    c.expect("<PP_QFCOEF>")
                    co = c.array(nqf * nqlc)
                    c.expect("</PP_QFCOEF>")
                    for L in range(nqlc):
                        for k in range(nqf):
                            qf[k + nqf * (L + nqlc * (i + nbeta * j))] = co[k + nqf * L]
                            qf[k + nqf * (L + nqlc * (j + nbeta * i))] = co[k + nqf * L]
        extra = f"<PP_QFCOEF>{' '.join(qf)}</PP_QFCOEF><PP_RINNER>{' '.join(rin)}</PP_RINNER>" if nqf > 0 else ""
        aug = f'<PP_AUGMENTATION q_with_l="F" nqf="{nqf}" nqlc="{nqlc}"><PP_Q>{" ".join(q)}</PP_Q>{extra}{"".join(qij)}</PP_AUGMENTATION>'
    chis = []
    if "PP_PSWFC" in secs:
        c = Cursor(secs["PP_PSWFC"])
        for k in range(nwfc):
            label, l, occ = c.head(3)
            chis.append(f'<PP_CHI.{k + 1} label="{label}" l="{l}" occupation="{occ}">{" ".join(c.array(mesh))}</PP_CHI.{k + 1}>')
    core = f"<PP_NLCC>{' '.join(Cursor(secs['PP_NLCC']).array(mesh))}</PP_NLCC>" if "PP_NLCC" in secs else ""
    rho = f"<PP_RHOATOM>{' '.join(Cursor(secs['PP_RHOATOM']).array(mesh))}</PP_RHOATOM>" if "PP_RHOATOM" in secs else ""
    header = (f'<PP_HEADER element="{element}" pseudo_type="{"US" if us else "NC"}" relativistic="scalar" '
              f'is_ultrasoft="{"T" if us else "F"}" is_paw="F" has_so="F" has_gipaw="{"T" if gipaw else "F"}" '
              f'is_coulomb="F" core_correction="{"T" if nlcc else "F"}" functional="{functional}" z_valence="{zval}" '
              f'mesh_size="{mesh}" number_of_wfc="{nwfc}" number_of_proj="{nbeta}" l_max="{lmax}"/>')
    return (f'<UPF version="2.0.1">{header}<PP_MESH><PP_R>{" ".join(r)}</PP_R><PP_RAB>{" ".join(rab)}</PP_RAB></PP_MESH>'
            f'{core}<PP_LOCAL>{" ".join(local)}</PP_LOCAL><PP_NONLOCAL>{"".join(betas)}'
            f'<PP_DIJ>{" ".join(dij)}</PP_DIJ>{aug}</PP_NONLOCAL><PP_PSWFC>{"".join(chis)}</PP_PSWFC>{rho}</UPF>')


def sanitize(text):
    """PP_INFO removal (opaque free text, may hold unescaped & and <), bare '&' escaping."""
    text = re.sub(r"<PP_INFO\b.*?</PP_INFO>", "<PP_INFO/>", text, flags=re.S)
    return re.sub(r"&(?!(amp|lt|gt|quot|apos|#[0-9]+|#x[0-9a-fA-F]+);)", "&amp;", text)


def classify(root):
    version = (root.get("version") or "").strip()
    if version not in ("2.0", "2.0.0", "2.0.1"):
        raise Rejected("upf_version", version)
    h = only(root, "PP_HEADER")
    if boolean(h.get("has_so")) or only(root, "PP_SPIN_ORB", False) is not None:
        raise Rejected("spin_orbit")
    if (h.get("relativistic") or "scalar").strip().lower() == "full":
        raise Rejected("fully_relativistic")
    if boolean(h.get("is_coulomb")):
        raise Rejected("bare_coulomb")
    ptype = (h.get("pseudo_type") or "").strip().upper()
    us, paw = boolean(h.get("is_ultrasoft")), boolean(h.get("is_paw"))
    nl = only(root, "PP_NONLOCAL", False)
    has_aug = nl is not None and only(nl, "PP_AUGMENTATION", False) is not None
    has_paw = only(root, "PP_PAW", False) is not None
    has_full = only(root, "PP_FULL_WFC", False) is not None
    if ptype == "PAW":
        if not paw or not (has_aug and has_paw and has_full):
            raise Invalid("inconsistent PAW class flags/sections")
        return "PAW"
    if ptype in ("US", "USPP"):
        if paw or not us or not has_aug or has_paw:
            raise Invalid("inconsistent USPP class flags/sections")
        return "USPP"
    if paw or us or has_aug or has_paw:
        raise Invalid("inconsistent class flags/sections")
    if boolean(h.get("has_gipaw")) or any(c.tag.startswith("PP_GIPAW") for c in root):
        raise Rejected("gipaw")
    if boolean(h.get("paw_as_gipaw")):
        raise Rejected("paw_as_gipaw")
    return "NC"


UNITS = {"PP_LOCAL": "Ry", "PP_DIJ": "Ry", "PP_AE_VLOC": "Ry", "PP_AEVLOC": "Ry",
         "PP_R": "Bohr", "PP_RAB": "Bohr", "PP_NLCC": "Bohr^-3", "PP_AE_NLCC": "Bohr^-3",
         "PP_AE_RHO_ATC": "Bohr^-3", "PP_PS_RHO_ATC": "Bohr^-3", "PP_BETA": "Bohr^-1/2"}


def check_units(el):
    unit = el.get("units")
    if unit is not None and unit.strip() != UNITS.get(el.tag.split(".")[0], ""):
        raise Rejected("units", f"{el.tag} {unit}")
    for c in el:
        check_units(c)


def index_tag(tag, prefix, parts):
    if not tag.startswith(prefix):
        return None
    bits = tag[len(prefix):].split(".")
    if len(bits) != parts or not all(b.isdigit() for b in bits):
        return None
    return [int(b) for b in bits]


def read(text):
    if is_v1(text):
        return read(v1_to_v2(text))
    root = ET.fromstring(sanitize(text))
    if root.tag != "UPF":
        raise Invalid("root is not UPF")
    cls = classify(root)
    if cls == "NC":
        raise Rejected("nc_out_of_scope", "this oracle reads USPP/PAW only")
    gipaw = False
    for c in root:
        if c.tag.startswith("PP_GIPAW"):
            gipaw = True  # GIPAW reconstruction data: ignored, recorded
            continue
        if c.tag not in ("PP_INFO", "PP_HEADER", "PP_MESH", "PP_NLCC", "PP_LOCAL", "PP_NONLOCAL",
                         "PP_PSWFC", "PP_FULL_WFC", "PP_RHOATOM", "PP_PAW"):
            raise Rejected("section", c.tag)
    check_units(root)
    h = only(root, "PP_HEADER")
    out = {"class": cls}
    n = int(h.get("mesh_size"))
    np_ = int(h.get("number_of_proj"))
    out["z_valence"] = float(h.get("z_valence"))
    mesh = only(root, "PP_MESH")
    r = numbers(only(mesh, "PP_R"))
    rab = numbers(only(mesh, "PP_RAB"))
    if len(r) != n or len(rab) != n:
        raise Invalid("mesh length")
    out["r"], out["rab"] = r, rab
    local = numbers(only(root, "PP_LOCAL"))
    if len(local) != n:
        raise Invalid("PP_LOCAL length")
    out["local_ha"] = [0.5 * v for v in local]
    nl = only(root, "PP_NONLOCAL")
    ls = []
    rcutus = []
    for i in range(1, np_ + 1):
        b = only(nl, f"PP_BETA.{i}")
        l = int(b.get("angular_momentum"))
        if l > 3:
            raise Rejected("projector_l", str(l))
        ls.append(l)
        if b.get("ultrasoft_cutoff_radius") is not None:
            rcutus.append(float(b.get("ultrasoft_cutoff_radius")))
        bv = numbers(b)
        if not bv or len(bv) > n:
            raise Invalid("PP_BETA length")
        out[f"beta.{i - 1}"] = bv + [0.0] * (n - len(bv))  # zero beyond the stored samples
    dij = [0.5 * v for v in numbers(only(nl, "PP_DIJ"))]
    if len(dij) != np_ * np_:
        raise Invalid("PP_DIJ size")
    out["dij_ha"] = dij
    aug = only(nl, "PP_AUGMENTATION")
    q_with_l = boolean(aug.get("q_with_l"))
    nqf = int(aug.get("nqf", "0"))
    nqlc = int(aug.get("nqlc", str(2 * max(ls + [0]) + 1)))
    shape = aug.get("shape")
    if shape is not None and shape.strip().upper() not in ("PSQ", "GAUSS", "SINC", "BESSEL"):
        raise Rejected("augmentation_shape", shape)
    q = numbers(only(aug, "PP_Q"))
    for i in range(np_):
        for j in range(np_):
            if abs(q[i * np_ + j] - q[j * np_ + i]) > SYM_TOL:
                raise Invalid("PP_Q not symmetric")
            if ls[i] != ls[j] and q[i * np_ + j] != 0.0:
                raise Invalid("PP_Q cross-l")
    out["q_integrals"] = q
    out["q_with_l"] = 1.0 if q_with_l else 0.0
    out["nqf"], out["nqlc"] = float(nqf), float(nqlc)
    rinner, qfcoef = [], []
    if nqf > 0:
        rinner = numbers(only(aug, "PP_RINNER"))
        qfcoef = numbers(only(aug, "PP_QFCOEF"))
        if len(rinner) != nqlc or len(qfcoef) != nqf * nqlc * np_ * np_:
            raise Invalid("PP_RINNER/PP_QFCOEF size")
    out["r_inner"], out["qfcoef"] = rinner, qfcoef
    mp = only(aug, "PP_MULTIPOLES", False)
    if mp is not None:
        out["multipoles"] = numbers(mp)
    raw = {}
    for c in aug:
        key = index_tag(c.tag, "PP_QIJL.", 3) if q_with_l else index_tag(c.tag, "PP_QIJ.", 2)
        if key is None:
            if c.tag not in ("PP_Q", "PP_MULTIPOLES", "PP_QFCOEF", "PP_RINNER"):
                raise Rejected("section", c.tag)
            continue
        v = numbers(c)
        if not v or len(v) > n:
            raise Invalid(f"{c.tag} length")
        raw[tuple(key)] = v + [0.0] * (n - len(v))
    defect = 0.0
    for i in range(np_):
        for j in range(i, np_):
            for L in allowed(ls[i], ls[j]):
                key = (i + 1, j + 1, L) if q_with_l else (i + 1, j + 1)
                vals = list(raw[key])
                if nqf > 0 and rinner[L] > 0.0:
                    base = nqf * (L + nqlc * (i + np_ * j))
                    c = qfcoef[base:base + nqf]
                    for k in range(n):
                        if r[k] >= rinner[L]:
                            break
                        r2 = r[k] * r[k]
                        p = 0.0
                        for ck in reversed(c):
                            p = p * r2 + ck
                        rl = 1.0
                        for _ in range(L + 2):
                            rl *= r[k]
                        vals[k] = p * rl
                out[f"qfuncl.{i}.{j}.{L}"] = vals
                if L == 0 and ls[i] == ls[j]:
                    defect = max(defect, abs(q[i * np_ + j] - simpson(vals, rab)))
    if not math.isfinite(defect) or defect > Q_CORRUPT:
        raise Invalid(f"corrupt augmentation: monopole defect {defect}")
    out["max_q_integral_defect"] = defect
    if defect > Q_TOL:
        out["monopole_defect_warning"] = defect
    hdr = only(root, "PP_HEADER")
    out["gipaw_data_ignored"] = 1.0 if (gipaw or boolean(hdr.get("has_gipaw")) or boolean(hdr.get("paw_as_gipaw"))) else 0.0
    core = only(root, "PP_NLCC", False)
    if core is not None:
        out["ps_core"] = numbers(core)
    if cls == "PAW":
        paw = only(root, "PP_PAW")
        for c in paw:
            if c.tag not in ("PP_OCCUPATIONS", "PP_AE_NLCC", "PP_AE_RHO_ATC", "PP_AE_VLOC",
                             "PP_AEVLOC", "PP_PS_RHO_ATC"):
                raise Rejected("section", c.tag)
        if paw.get("core_energy") is not None:
            out["core_energy_ha"] = 0.5 * float(paw.get("core_energy").replace("d", "e").replace("D", "e"))
        raug = float(aug.get("cutoff_r", aug.get("raug")))
        iraug = int(aug.get("cutoff_r_index", aug.get("iraug")))
        if not 2 <= iraug <= n:
            raise Invalid("cutoff_r_index outside the mesh")
        from_index = raug < 0.0  # ld1 sentinel cutoff_r = -1: use r(cutoff_r_index), one-based
        if from_index:
            raug = r[iraug - 1]
        if not raug > 0.0:
            raise Invalid("cutoff_r must be positive or negative (sentinel)")
        out["raug"], out["iraug"] = raug, float(iraug)
        out["raug_from_index"] = 1.0 if from_index else 0.0
        tail_r = max([raug] + rcutus)
        out["tail_check_radius"] = tail_r
        n_int = min(max(bisect.bisect_left(r, tail_r) + 1, 2), n)
        out["lmax_aug"] = float(int(aug.get("l_max_aug", aug.get("lmax_aug", str(2 * max(ls))))))
        ae_core = only(paw, "PP_AE_NLCC", False)
        if ae_core is None:
            ae_core = only(paw, "PP_AE_RHO_ATC")
        out["ae_core"] = numbers(ae_core)
        out["ae_core_charge"] = simpson([4.0 * math.pi * r[k] * r[k] * out["ae_core"][k] for k in range(n)], rab)
        vloc = only(paw, "PP_AE_VLOC", False)
        if vloc is None:
            vloc = only(paw, "PP_AEVLOC", False)
        if vloc is not None:
            out["ae_vloc_ha"] = [0.5 * v for v in numbers(vloc)]
        out["occupations"] = numbers(only(paw, "PP_OCCUPATIONS"))
        full = only(root, "PP_FULL_WFC")
        ae, ps = [], []
        for i in range(1, np_ + 1):
            a = numbers(only(full, f"PP_AEWFC.{i}"))
            p = numbers(only(full, f"PP_PSWFC.{i}"))
            ae.append(a + [0.0] * (n - len(a)))
            ps.append(p + [0.0] * (n - len(p)))
            out[f"ae_wfc.{i - 1}"], out[f"ps_wfc.{i - 1}"] = ae[-1], ps[-1]
        tail = max([abs(ae[i][k] - ps[i][k]) for i in range(np_) for k in range(n) if r[k] > tail_r] + [0.0])
        out["ae_ps_support_index"] = float(max([k + 1 for i in range(np_) for k in range(n)
                                                if abs(ae[i][k] - ps[i][k]) > TAIL_TOL] + [0]))
        out["q_support_index"] = float(max(
            max([k + 1 for k, v in enumerate(vals) if v != 0.0] + [0])
            for key, vals in out.items() if key.startswith("qfuncl.")))
        if tail > TAIL_TOL:
            raise Invalid(f"PAW tail defect {tail}")
        charge = 0.0
        for i in range(np_):
            for j in range(i, np_):
                if ls[i] == ls[j]:
                    m = simpson([ae[i][k] * ae[j][k] - ps[i][k] * ps[j][k] for k in range(n_int)], rab, n_int)
                    charge = max(charge, abs(m - q[i * np_ + j]))
        if charge > CHARGE_TOL:
            raise Invalid(f"PAW charge defect {charge}")
        out["max_tail_defect"], out["max_charge_defect"] = tail, charge
    return out


def main(argv):
    if len(argv) != 2:
        sys.stderr.write("usage: parse_uspp_paw_upf.py FILE\n")
        return 64
    data = open(argv[1], "rb").read()
    print("sha256", hashlib.sha256(data).hexdigest())
    try:
        out = read(data.decode("utf-8", errors="strict"))
    except Rejected as e:
        print("status rejected", e)
        return 2
    except (Invalid, ET.ParseError, KeyError, ValueError, TypeError, IndexError) as e:
        print("status invalid", type(e).__name__, str(e).replace("\n", " "))
        return 3
    print("status ok", out.pop("class"))
    for key, value in out.items():
        if isinstance(value, list):
            print(key, len(value), " ".join(repr(v) for v in value))
        else:
            print(key, 1, repr(value))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
