import os

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".dcm"}
MAX_FILE_SIZE_MB = 10

def allowed_file(filename: str) -> bool:
    ext = os.path.splitext(filename.lower())[1]
    return ext in ALLOWED_EXTENSIONS

def validate_file(file) -> None:
    """
    Raises ValueError with clear message if validation fails.
    """
    if file.filename == "":
        raise ValueError("No file uploaded.")

    if not allowed_file(file.filename):
        raise ValueError("Unsupported file type. Allowed: JPG, PNG, DICOM.")

    file.seek(0, os.SEEK_END)
    size_mb = file.tell() / (1024 * 1024)
    file.seek(0)

    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError("File size exceeds 10 MB limit.")
