# PowerShell script for setting up Chess ML Engine with CUDA on Windows
# Run this script from the project root directory

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Chess ML Engine - CUDA Setup for Windows" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Check if running from project root
if (-not (Test-Path "requirements.txt")) {
    Write-Host "Error: Please run this script from the project root directory" -ForegroundColor Red
    exit 1
}

# Step 1: Check Python
Write-Host "`n[1/6] Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "Error: Python not found. Please install Python 3.8+ from python.org" -ForegroundColor Red
    exit 1
}

# Step 2: Check NVIDIA GPU
Write-Host "`n[2/6] Checking for NVIDIA GPU..." -ForegroundColor Yellow
try {
    $gpuInfo = nvidia-smi
    Write-Host "NVIDIA GPU detected!" -ForegroundColor Green
    # Extract GPU name from nvidia-smi output
    if ($gpuInfo -match "NVIDIA.*?(\d+ \w+)") {
        Write-Host "GPU: $($matches[1])" -ForegroundColor Cyan
    }
} catch {
    Write-Host "Warning: NVIDIA GPU not detected or drivers not installed" -ForegroundColor Yellow
    Write-Host "You can still run with CPU, but training will be much slower" -ForegroundColor Yellow
    $useGPU = $false
}

# Step 3: Create virtual environment
Write-Host "`n[3/6] Setting up Python virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "Virtual environment already exists, skipping creation" -ForegroundColor Cyan
} else {
    python -m venv venv
    Write-Host "Virtual environment created" -ForegroundColor Green
}

# Step 4: Activate virtual environment
Write-Host "`n[4/6] Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error activating virtual environment" -ForegroundColor Red
    Write-Host "Trying alternate activation method..." -ForegroundColor Yellow
    . .\venv\Scripts\Activate.ps1
}

Write-Host "Virtual environment activated" -ForegroundColor Green

# Step 5: Install PyTorch with CUDA
Write-Host "`n[5/6] Installing PyTorch with CUDA support..." -ForegroundColor Yellow

# Try to detect CUDA version
$cudaVersion = "11.8"  # Default to 11.8 (most compatible)
if (Get-Command nvcc -ErrorAction SilentlyContinue) {
    $nvccOutput = nvcc --version
    if ($nvccOutput -match "release (\d+\.\d+)") {
        $cudaVersion = $matches[1]
        Write-Host "Detected CUDA version: $cudaVersion" -ForegroundColor Cyan
        
        if ($cudaVersion -match "^12\.\d+") {
            $cudaVersion = "cu121"
        } elseif ($cudaVersion -match "^11\.\d+") {
            $cudaVersion = "cu118"
        } else {
            Write-Host "Using default CUDA 11.8 index" -ForegroundColor Yellow
            $cudaVersion = "cu118"
        }
    }
}

Write-Host "Installing PyTorch with CUDA $cudaVersion..." -ForegroundColor Cyan
python -m pip install --upgrade pip --quiet
python -m pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$cudaVersion" --quiet

if ($LASTEXITCODE -eq 0) {
    Write-Host "PyTorch installed successfully" -ForegroundColor Green
} else {
    Write-Host "Warning: PyTorch installation may have failed" -ForegroundColor Yellow
}

# Step 6: Install project dependencies I need to handle the last step...
Write-Host "`n[6/6] Installing project dependencies..." -ForegroundColor Yellow
python -m pip install -r requirements.txt --quiet

# Additional dependencies for Jupyter and training
python -m pip install jupyter ipywidgets ipython tensorboard tqdm kaggle --quiet

Write-Host "Dependencies installed" -ForegroundColor Green

# Verify CUDA
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  Verifying CUDA Installation" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n============================================================" -ForegroundColor Green
    Write-Host "  Setup Complete!" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
    
    Write-Host "`nNext steps:" -ForegroundColor Yellow
    Write-Host "1. Activate the environment: .\venv\Scripts\Activate.ps1" -ForegroundColor White
    Write-Host "2. Run CUDA test: python test_cuda_setup.py" -ForegroundColor White
    Write-Host "3. Create dataset: python scripts/download_dataset.py --create-sample" -ForegroundColor White
    Write-Host "4. Train model: python scripts/train_model.py --data-path data/chess_evaluations.csv" -ForegroundColor White
    Write-Host "5. Start API: uvicorn src.api.app:app --reload" -ForegroundColor White
    
    Write-Host "`nFor detailed instructions, see:" -ForegroundColor Cyan
    Write-Host "  - CUDA_SETUP_GUIDE.md (CUDA setup)" -ForegroundColor White
    Write-Host "  - README.md (general information)" -ForegroundColor White
} else {
    Write-Host "`nSetup completed with warnings. Please run test_cuda_setup.py??" -ForegroundColor Yellow
}

Write-Host "`nPress any key to continue..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
