from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydicom.dataset import Dataset


def anonymize(dataset: Dataset, *, uid_map: dict[str, str] | None = None) -> Dataset:
    """Remove common identifying metadata from a copy, including nested datasets.

    This is partial metadata redaction. Review pixels, overlays, remaining text and
    other identifiers before sharing. This does not implement a full confidentiality profile.

    Args:
        dataset: A pydicom dataset. The input is left untouched.
        uid_map: Reuse one private mapping across related files to preserve references.
            The dictionary is updated in place. None creates a fresh mapping.

    Returns:
        A copied dataset with private tags and common identifiers removed and instance
        UIDs remapped. Pixel data is unchanged and may still identify a patient.
    """
    from pydicom.uid import generate_uid

    result = deepcopy(dataset)
    mapping = {} if uid_map is None else uid_map
    remove = {
        "AccessionNumber",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "StationName",
        "DeviceSerialNumber",
        "StudyID",
        "StudyDescription",
        "SeriesDescription",
        "ProtocolName",
        "ImageComments",
        "RequestAttributesSequence",
        "OriginalAttributesSequence",
        "SourceApplicationEntityTitle",
        "SendingApplicationEntityTitle",
        "ReceivingApplicationEntityTitle",
        "PrivateInformation",
        "PrivateInformationCreatorUID",
        "IssuerOfPatientID",
        "DigitalSignaturesSequence",
        "EncryptedAttributesSequence",
        "PatientIdentityRemoved",
        "DeidentificationMethod",
        "DeidentificationMethodCodeSequence",
    }

    def replace(value: str) -> str:
        if value and value not in mapping:
            mapping[value] = generate_uid()
        return mapping.get(value, value)

    def scrub(ds: Dataset) -> None:
        for element in list(ds):
            key = element.keyword
            if (
                element.tag.is_private
                or element.tag.group == 0x0010
                or key in remove
                or element.VR in {"PN", "DA", "DT", "TM"}
            ):
                del ds[element.tag]
            elif element.VR == "SQ":
                for item in element.value:
                    scrub(item)
            elif (
                element.VR == "UI"
                and element.value
                and "ClassUID" not in key
                and "TransferSyntaxUID" not in key
                and key != "CodingSchemeUID"
            ):
                element.value = (
                    replace(element.value)
                    if element.VM == 1
                    else [replace(v) for v in element.value]
                )

    scrub(result)
    if getattr(result, "file_meta", None) is not None:
        scrub(result.file_meta)
    if getattr(result, "preamble", None) is not None:
        result.preamble = bytes(128)
    return result
