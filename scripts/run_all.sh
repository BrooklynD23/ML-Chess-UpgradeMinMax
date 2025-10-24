#!/bin/bash
# run_all.sh - Complete setup and launch script

set -e  # Exit on error

echo "🚀 Chess ML Engine - Setup and Launch"
echo "======================================"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
    exit 1
}

success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log "Checking prerequisites..."

    # Check Python
    if ! command -v python3 &> /dev/null; then
        error "Python 3 is not installed"
    fi

    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
    log "Found Python $PYTHON_VERSION"

    # Check pip
    if ! command -v pip3 &> /dev/null; then
        error "pip3 is not installed"
    fi

    # Check Docker
    if ! command -v docker &> /dev/null; then
        warning "Docker not found, will run in local mode"
        USE_DOCKER=false
    else
        USE_DOCKER=true
        log "Docker found"
    fi

    success "Prerequisites check passed"
}

# Setup Python environment
setup_python() {
    log "Setting up Python environment..."

    # Create virtual environment if it doesn't exist
    if [ ! -d "venv" ]; then
        log "Creating virtual environment..."
        python3 -m venv venv
    fi

    # Activate virtual environment
    source venv/bin/activate

    # Upgrade pip
    log "Upgrading pip..."
    pip install --upgrade pip --quiet

    # Install requirements
    log "Installing requirements..."
    pip install -r requirements.txt --quiet

    success "Python environment ready"
}

# Download or create dataset
setup_dataset() {
    log "Setting up chess dataset..."

    # Check if dataset already exists
    if [ -f "data/chess_evaluations.csv" ]; then
        log "Dataset already exists, skipping download"
    else
        log "Creating sample dataset..."
        python scripts/download_dataset.py --create-sample --sample-size 5000
        success "Dataset created"
    fi
}

# Train or load model
setup_model() {
    log "Setting up ML model..."

    # Check if pre-trained model exists
    if [ -f "models/production/chess_evaluator.pt" ]; then
        log "Using existing trained model"
    else
        log "No pre-trained model found."
        echo ""
        echo "Options:"
        echo "  1. Train a new model (recommended for production)"
        echo "  2. Use untrained model (for demo/testing only)"
        echo ""
        read -p "Enter choice (1 or 2): " choice

        if [ "$choice" == "1" ]; then
            log "Training new model (this may take a while)..."
            echo ""

            python scripts/train_model.py \
                --data-path "data/chess_evaluations.csv" \
                --output-path "models/production/chess_evaluator.pt" \
                --epochs 10 \
                --batch-size 64 \
                --learning-rate 0.001 \
                --max-samples 5000

            success "Model training complete"
        else
            log "Will use untrained model for demo"
            warning "Note: Untrained model will give random evaluations"
        fi
    fi
}

# Start services
start_services() {
    log "Starting services..."

    if [ "$USE_DOCKER" = true ]; then
        # Docker Compose mode
        log "Building Docker image..."
        docker-compose build

        log "Starting services with Docker Compose..."
        docker-compose up -d

        success "Services started with Docker Compose"
        echo ""
        log "Access the API at http://localhost:8000"
        log "API documentation at http://localhost:8000/docs"
        echo ""
        log "To view logs: docker-compose logs -f"
        log "To stop: docker-compose down"
    else
        # Local mode
        log "Starting in local mode..."

        # Activate venv
        source venv/bin/activate

        # Start backend
        log "Starting FastAPI backend..."
        uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload &
        BACKEND_PID=$!

        # Wait for server to start
        sleep 3

        success "Services started in local mode"
        echo ""
        log "API running at: http://localhost:8000"
        log "API Docs at: http://localhost:8000/docs"
        echo ""

        # Trap to cleanup on exit
        trap "kill $BACKEND_PID 2>/dev/null" EXIT

        # Wait for Ctrl+C
        log "Press Ctrl+C to stop all services"
        wait
    fi
}

# Main execution
main() {
    # Change to script directory
    cd "$(dirname "$0")/.."

    check_prerequisites
    setup_python
    setup_dataset
    setup_model
    start_services
}

# Parse arguments
if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo "Usage: ./scripts/run_all.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --help, -h     Show this help message"
    echo "  --docker       Force Docker mode"
    echo "  --local        Force local mode"
    echo ""
    echo "This script will:"
    echo "  1. Check prerequisites (Python, Docker)"
    echo "  2. Set up Python virtual environment"
    echo "  3. Download/create chess dataset"
    echo "  4. Train or load ML model"
    echo "  5. Start the API server"
    exit 0
elif [ "$1" = "--docker" ]; then
    USE_DOCKER=true
    main
elif [ "$1" = "--local" ]; then
    USE_DOCKER=false
    main
else
    main
fi

success "🎉 Chess ML Engine is ready!"
