"""Build 21-DoF M545 MuJoCo XML with active bucket pitch joint (J_SHOVEL) and solid 3D flat-back plate."""
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

SRC_XML = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/M545_whole_policy_20261207/paired_trench_ppo_v1/one_leg_mixed/step.xml")
OUT_XML = Path(__file__).resolve().parent / "m545_bucket.xml"


def build(src: Path = SRC_XML, out: Path = OUT_XML) -> Path:
    tree = ET.parse(src)
    root = tree.getroot()

    # 1. Add J_SHOVEL (bucket pitch hinge, axis 0 1 0) on ROTO_BASE (at tip of TELE).
    roto_base = root.find(".//body[@name='ROTO_BASE']")
    assert roto_base is not None, "ROTO_BASE body not found"
    if roto_base.find("joint[@name='J_SHOVEL']") is None:
        j = ET.Element(
            "joint",
            name="J_SHOVEL",
            axis="0 1 0",
            type="hinge",
            range="-2.2 1.8",
            damping="4000",
            armature="12",
            actuatorfrcrange="-180000 180000",
        )
        roto_base.insert(1, j)

    # Trim oversized placeholder wrist boxes so they fit inside the real quick-coupler envelope.
    for bname, pos_str, size_str in [
        ("ROTO_BASE", "0.101 -0.001 0.16", "0.20 0.28 0.22"),
        ("ROTO", "0.051 0.009 -0.14", "0.13 0.25 0.18"),
        ("ENDEFFECTOR", "0.127 0 -0.14", "0.13 0.25 0.18"),
    ]:
        body = root.find(f".//body[@name='{bname}']")
        assert body is not None
        g = body.find("geom")
        if g is not None:
            g.set("pos", pos_str)
            g.set("size", size_str)

    # 2. Replace degenerate 0-thickness 2D bucket_sole meshes for collision with a solid 3D flat-back plate
    # flush with the outer back sole (sole0..sole4, width 1.94m, length 0.46m, thickness 0.06m).
    # Normal angle alpha = 54 deg in SHOVEL frame -> rotation around Y by -(90 - 54) = -36 deg so plate's +Z
    # normal aligns with (cos 54, 0, sin 54) = (0.5878, 0, 0.8090)!
    # Outer surface passes through (0.540, 0, 0.188) -> plate center inset by 0.03 m along -normal:
    # center = (0.540 - 0.03*0.5878, 0, 0.188 - 0.03*0.8090) = (0.5224, 0, 0.1637)
    shovel = root.find(".//body[@name='SHOVEL']")
    assert shovel is not None, "SHOVEL body not found"
    for g in shovel.findall("geom"):
        name = g.attrib.get("name", "")
        if name.startswith(("bucket_sole", "bucket_cheek", "bucket_mount")):
            # Keep visual mesh only; solid bucket_back_plate handles clean box/cyl/hfield contact
            g.set("contype", "0")
            g.set("conaffinity", "0")
        elif name == "bucket_edge":
            g.set("friction", "0.75 0.01 0.002")

    # Wait: check Ry(theta) * [0, 0, 1]^T = [sin(theta), 0, cos(theta)]^T!
    # We want [sin(theta), 0, cos(theta)] = [cos(54 deg), 0, sin(54 deg)] = [sin(36 deg), 0, cos(36 deg)]
    # -> theta = +36 deg (+0.6283 rad) around +Y!
    theta = np.radians(36.0)
    qw, qy = float(np.cos(theta / 2.0)), float(np.sin(theta / 2.0))
    if shovel.find("geom[@name='bucket_back_plate']") is None:
        ET.SubElement(
            shovel,
            "geom",
            name="bucket_back_plate",
            type="box",
            pos="0.538 0 0.185",
            quat=f"{qw:.6f} 0 {qy:.6f} 0",
            size="0.25 0.98 0.035",
            contype="2",
            conaffinity="1",
            friction="0.88 0.01 0.002",
            solref="0.03 1",
            solimp="0.82 0.94 0.006",
            rgba="0.15 0.72 0.30 0.85",
        )

    if shovel.find("site[@name='bucket_back_site']") is None:
        ET.SubElement(
            shovel,
            "site",
            name="bucket_back_site",
            pos="0.540 0 0.188",
            size="0.06",
            rgba="0.1 0.9 0.2 0.9",
        )

    # 3. Set realistic M545 hydraulic cylinder torque/force limits (14.6t machine, ~320 bar cylinders):
    # J_BOOM twin lift cylinders: +-420 kN*m; J_DIPPER: +-280 kN*m; J_TELE: +-180 kN; J_SHOVEL: +-180 kN*m.
    act = root.find("actuator")
    assert act is not None
    arm_limits = {
        "J_BOOM": ("900000", "0 -900000 -130000", "-420000 420000"),
        "J_DIPPER": ("750000", "0 -750000 -110000", "-280000 280000"),
        "J_TELE": ("750000", "0 -750000 -110000", "-180000 180000"),
    }
    for gen in act.findall("general"):
        jn = gen.attrib.get("joint", "")
        if jn in arm_limits:
            gp, bp, fr = arm_limits[jn]
            gen.set("gainprm", gp)
            gen.set("biasprm", bp)
            gen.set("forcerange", fr)
    if act.find("general[@joint='J_SHOVEL']") is None:
        ET.SubElement(
            act,
            "general",
            joint="J_SHOVEL",
            biastype="affine",
            gainprm="520000",
            biasprm="0 -520000 -65000",
            forcerange="-180000 180000",
        )

    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=False)
    return out


if __name__ == "__main__":
    p = build()
    print("Built:", p)
