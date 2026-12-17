#!/usr/bin/env python3
"""Turn the rigged glTF export of the Amane Lua 3D model into a VRM 1.0 file.

The Blender armature already uses the VRM 1.0 humanoid bone names, is in a
T-pose and faces +Z in glTF, so this only adds the VRM extensions to the GLB:

  VRMC_vrm              meta (name, author, licence and usage terms), the
                        humanoid map (bone name -> node), first-person
                        annotation and an optional thumbnail
  VRMC_materials_mtoon  toon shading on the body material: the shade is the
                        base texture times a lavender shade colour (same
                        look as the Blender toon material), parametric rim
                        and a world-space outline 2.5 mm wide

usage: amane3d_vrm.py IN.glb OUT.vrm [--thumbnail THUMB.jpg|png] [--meta meta.json]

--meta overrides any of the meta fields below (JSON object).
"""
import json
import struct
import sys

HUMAN_BONES = [
    "hips", "spine", "chest", "upperChest", "neck", "head",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
    "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
]
REQUIRED = {"hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand",
            "rightUpperArm", "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg",
            "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot"}

# Conservative defaults: the character is the owner's own design, so others
# may only use it personally, non-commercially, with credit, unmodified.
META = {
    "name": "Amane Lua",
    "version": "1.0",
    "authors": ["Amane Lua project"],
    "licenseUrl": "https://vrm.dev/licenses/1.0/",
    "avatarPermission": "onlyAuthor",
    "allowExcessivelyViolentUsage": False,
    "allowExcessivelySexualUsage": False,
    "commercialUsage": "personalNonProfit",
    "allowPoliticalOrReligiousUsage": False,
    "allowAntisocialOrHateUsage": False,
    "creditNotation": "required",
    "allowRedistribution": False,
    "modification": "prohibited",
}

MTOON = {
    "specVersion": "1.0",
    "transparentWithZWrite": False,
    "renderQueueOffsetNumber": 0,
    "shadeColorFactor": [0.78, 0.74, 0.92],
    "shadingShiftFactor": -0.2,
    "shadingToonyFactor": 0.95,
    "giEqualizationFactor": 0.9,
    "matcapFactor": [0.0, 0.0, 0.0],
    "parametricRimColorFactor": [0.18, 0.16, 0.22],
    "parametricRimFresnelPowerFactor": 5.0,
    "parametricRimLiftFactor": 0.0,
    "rimLightingMixFactor": 1.0,
    "outlineWidthMode": "worldCoordinates",
    "outlineWidthFactor": 0.0025,
    "outlineColorFactor": [0.16, 0.12, 0.24],
    "outlineLightingMixFactor": 1.0,
    "uvAnimationScrollXSpeedFactor": 0.0,
    "uvAnimationScrollYSpeedFactor": 0.0,
    "uvAnimationRotationSpeedFactor": 0.0,
}


def read_glb(path):
    b = open(path, "rb").read()
    magic, version, _ = struct.unpack("<III", b[:12])
    assert magic == 0x46546C67 and version == 2, "not a glTF 2.0 binary"
    off, js, bin_ = 12, None, b""
    while off < len(b):
        ln, kind = struct.unpack("<II", b[off:off + 8])
        chunk = b[off + 8:off + 8 + ln]
        if kind == 0x4E4F534A:
            js = json.loads(chunk)
        elif kind == 0x004E4942:
            bin_ = chunk
        off += 8 + ln
    return js, bytearray(bin_)


def write_glb(path, js, bin_):
    j = json.dumps(js, separators=(",", ":"), ensure_ascii=False).encode()
    j += b" " * (-len(j) % 4)
    bin_ = bytes(bin_) + b"\0" * (-len(bin_) % 4)
    total = 12 + 8 + len(j) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(j), 0x4E4F534A) + j)
        f.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)
    return total


def add_image(js, bin_, path):
    data = open(path, "rb").read()
    bin_ += b"\0" * (-len(bin_) % 4)
    view = {"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data)}
    bin_ += data
    js["buffers"][0]["byteLength"] = len(bin_)
    js["bufferViews"].append(view)
    mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    js.setdefault("images", []).append({"name": "thumbnail", "bufferView": len(js["bufferViews"]) - 1,
                                        "mimeType": mime})
    return len(js["images"]) - 1


def main():
    src, dst = sys.argv[1:3]
    thumb = sys.argv[sys.argv.index("--thumbnail") + 1] if "--thumbnail" in sys.argv else None
    meta_p = sys.argv[sys.argv.index("--meta") + 1] if "--meta" in sys.argv else None
    js, bin_ = read_glb(src)
    names = {n.get("name"): i for i, n in enumerate(js["nodes"])}
    joints = set(js["skins"][0]["joints"])
    bones = {}
    for b in HUMAN_BONES:
        if b in names:
            assert names[b] in joints, f"{b} is not a skin joint"
            bones[b] = {"node": names[b]}
    missing = REQUIRED - set(bones)
    assert not missing, f"missing required humanoid bones: {sorted(missing)}"

    meta = dict(META)
    if meta_p:
        meta.update(json.load(open(meta_p)))
    if thumb:
        meta["thumbnailImage"] = add_image(js, bin_, thumb)  # an image index in VRM 1.0

    mesh_nodes = [i for i, n in enumerate(js["nodes"]) if "mesh" in n]
    # skinned meshes ignore parent transforms: lift them to the scene root
    # (their parent, the armature object, has an identity transform)
    for parent in js["nodes"]:
        kids = parent.get("children", [])
        for i in [k for k in kids if "skin" in js["nodes"][k]]:
            assert not any(k in parent for k in ("translation", "rotation", "scale", "matrix")), "parent not identity"
            kids.remove(i)
            js["scenes"][js.get("scene", 0)]["nodes"].append(i)
        if "children" in parent and not kids:
            del parent["children"]
    vrm = {
        "specVersion": "1.0",
        "meta": meta,
        "humanoid": {"humanBones": bones},
        "firstPerson": {"meshAnnotations": [{"node": i, "type": "auto"} for i in mesh_nodes]},
    }
    js.setdefault("extensions", {})["VRMC_vrm"] = vrm
    for m in js["materials"]:
        tex = m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        mt = dict(MTOON, shadeMultiplyTexture={"index": tex})
        m.setdefault("extensions", {})["VRMC_materials_mtoon"] = mt
        m["pbrMetallicRoughness"]["metallicFactor"] = 0.0
        m["pbrMetallicRoughness"]["roughnessFactor"] = 1.0
    used = js.setdefault("extensionsUsed", [])
    for e in ("VRMC_vrm", "VRMC_materials_mtoon"):
        if e not in used:
            used.append(e)
    js["asset"]["generator"] = "Amane Lua pipeline (Blender via Baku + amane3d_vrm.py)"
    size = write_glb(dst, js, bin_)
    print(dst, f"{size / 1e6:.2f} MB", f"{len(bones)} humanoid bones", "thumbnail" if thumb else "")


if __name__ == "__main__":
    main()
