# setup_project.ps1
# Creates the Face_Anti_Spoofing project structure (safe to re-run: never overwrites existing files)

$Root = "Face_Anti_Spoofing"

# 1. Directories
$Dirs = @(
    "config",
    "dataset/raw",
    "dataset/processed",
    "models",
    "preprocessing",
    "training",
    "detection",
    "database",
    "utils",
    "tests",
    "outputs/plots",
    "outputs/reports",
    "logs",
    "assets/screenshots"
)

foreach ($Dir in $Dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root $Dir) | Out-Null
}

# 2. Python package markers (empty __init__.py files)
$Packages = @("config", "models", "preprocessing", "training", "detection", "database", "utils", "tests")

foreach ($Pkg in $Packages) {
    $InitFile = Join-Path $Root "$Pkg/__init__.py"
    if (-not (Test-Path $InitFile)) {
        New-Item -ItemType File -Path $InitFile | Out-Null
    }
}

# 3. .gitkeep files so empty folders are tracked by Git
$KeepDirs = @("dataset/raw", "dataset/processed", "outputs/plots", "outputs/reports", "logs", "assets/screenshots")

foreach ($Dir in $KeepDirs) {
    $KeepFile = Join-Path $Root "$Dir/.gitkeep"
    if (-not (Test-Path $KeepFile)) {
        New-Item -ItemType File -Path $KeepFile | Out-Null
    }
}

# 4. Empty module files, filled in during later phases
$Files = @(
    "app.py",
    "requirements.txt",
    "README.md",
    "config/settings.py",
    "models/cnn_model.py",
    "preprocessing/image_preprocessing.py",
    "training/train.py",
    "detection/face_detection.py",
    "detection/anti_spoofing.py",
    "database/database.py",
    "utils/metrics.py"
)

foreach ($File in $Files) {
    $FilePath = Join-Path $Root $File
    if (-not (Test-Path $FilePath)) {
        New-Item -ItemType File -Path $FilePath | Out-Null
    }
}

# 5. .gitignore
$GitIgnorePath = Join-Path $Root ".gitignore"
if (-not (Test-Path $GitIgnorePath)) {
    $GitIgnoreContent = @'
# Virtual environment
venv/
.venv/

# Python cache
__pycache__/
*.py[cod]
.pytest_cache/

# IDE
.vscode/
.idea/

# Datasets (large, licensed - never commit)
dataset/raw/*
dataset/processed/*
!dataset/raw/.gitkeep
!dataset/processed/.gitkeep

# Model weights (large) - share via GitHub Releases or Drive instead
models/*.pth
models/*.pt

# Generated outputs and logs
outputs/plots/*
outputs/reports/*
logs/*
!outputs/plots/.gitkeep
!outputs/reports/.gitkeep
!logs/.gitkeep

# Local database
database/*.db
database/*.sqlite3

# OS files
.DS_Store
Thumbs.db
'@
    Set-Content -Path $GitIgnorePath -Value $GitIgnoreContent -Encoding UTF8
}

Write-Host "Project structure created at: $(Resolve-Path $Root)" -ForegroundColor Green