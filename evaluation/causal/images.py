"""Build two small private layers over the exact, preloaded Orders base."""

import ast
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evaluation.capture.contracts import CaptureError, digest
from evaluation.capture.runtime import _json

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "apps/orders/app/main.py"
SOURCE_SHA = "51d822ac0762ed68609fc1c8d45665ea82e9da0ecaf5c4c0cb89801ef91bbc1a"
BEFORE = "record.quantity * record.unit_price"
AFTER = "record.quantity * record.missing_price"
PATCH_SHA = "5ebefd6c63265dc031a7cceed01072762d66158838d81768b0d8110216c83c3e"
REVIEWED = (
    "4406314051d1143c34a43de30778b761c208a5dee7857addc42ccd9404a3c4f2",
    "1485414a26ad49ab9ecb2da0aa3936884411427c81cc2f07ae2c91c96c3594a6",
    "9e51374cec665f3c28fb10a0eb508cb95c998aa0ceb190e27bf89a00b534cc90",
)
ORIGINAL = """        records = db.scalars(
            select(OrderRecord)
            .order_by(OrderRecord.created_at.desc())
            .limit(limit)
        ).all()

        return [serialize(record) for record in records]"""
COMMON = """        from app.b6_operations import operation

        with operation("checkout"):
            db.connection()
        with operation("read"):
            records = db.scalars(
                select(OrderRecord)
                .order_by(OrderRecord.created_at.desc())
                .limit(limit)
            ).all()
        with operation("serialization"):
            return [serialize(record) for record in records]"""


def sources():
    raw = SOURCE.read_bytes()
    text = raw.decode()
    if digest(raw) != SOURCE_SHA or text.count(ORIGINAL) != 1 or text.count(BEFORE) != 1:
        raise CaptureError("unreviewed_orders_source", "rejected")
    reference = text.replace(ORIGINAL, COMMON)
    variant = reference.replace(BEFORE, AFTER)
    ast.parse(reference)
    ast.parse(variant)
    items = reference.encode(), variant.encode(), (HERE / "instrumentation.py").read_bytes()
    if (tuple(map(digest, items)) != REVIEWED
            or digest((BEFORE + "\n" + AFTER + "\n").encode()) != PATCH_SHA):
        raise CaptureError("unreviewed_variant", "rejected")
    return items


def _image(runtime, name):
    entries = _json(runtime._call("image", "inspect", name))
    if len(entries) != 1:
        raise CaptureError("ambiguous_image", "rejected")
    return entries[0]


def check_image(runtime, role, identity=None):
    base = _image(runtime, "sha256:" + runtime.journal.record.base)
    owner = runtime.manifest.incident_id
    name = "shira-b6-" + owner + ":" + role
    built = _image(runtime, name)
    source = REVIEWED[0 if role == "reference" else 1]
    config = base["Config"].copy()
    config["Labels"] = {**(config.get("Labels") or {}), "shira.b6.image_owner": owner, "shira.b6.source": source}
    if (base["Id"] != "sha256:" + runtime.journal.record.base
            or built["RootFS"]["Layers"][:-1] != base["RootFS"]["Layers"] or built["Config"] != config
            or built["RepoTags"] != [name] or not re.fullmatch(r"sha256:[0-9a-f]{64}", built["Id"])
            or (identity and built["Id"] != "sha256:" + identity)):
        raise CaptureError("image_identity_mismatch", "rejected")
    return built["Id"][7:]


def build(runtime, private, save):
    """Only reviewed files enter the build context. Never pull or use a default daemon."""
    reference, variant, wrapper = sources()
    base_id = runtime.lab.images["orders"]
    runtime._check_engine()
    base = _image(runtime, "sha256:" + base_id)
    tags = [t for t in base["RepoTags"] or [] if re.fullmatch(r"[a-z0-9][a-z0-9._-]*:[a-zA-Z0-9._-]+", t)]
    if base["Id"] != "sha256:" + base_id or not tags or base["Config"]["WorkingDir"] != "/app":
        raise CaptureError("unverified_orders_base", "rejected")
    tag = sorted(tags)[0]
    for role, source in (("reference", reference), ("variant", variant)):
        runtime._check_engine()
        if _image(runtime, tag)["Id"] != base["Id"]:
            raise CaptureError("base_tag_changed", "rejected")
        name = "shira-b6-" + runtime.manifest.incident_id + ":" + role
        if runtime._call("image", "ls", "-q", "--filter", "reference=" + name):
            raise CaptureError("image_name_in_use", "rejected")
        save(role, None)
        with TemporaryDirectory(dir=private) as directory:
            context = Path(directory)
            (context / "main.py").write_bytes(source)
            (context / "b6_operations.py").write_bytes(wrapper)
            (context / "Dockerfile").write_text(
                f"FROM {tag}\nCOPY main.py b6_operations.py /app/app/\n"
            )
            runtime._call("build", "--pull=false", "--network=none", "--tag", name,
                          "--label", "shira.b6.image_owner=" + runtime.manifest.incident_id,
                          "--label", "shira.b6.source=" + digest(source), directory, timeout=60)
        save(role, check_image(runtime, role))
