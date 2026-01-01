# Makefile for Chess Engine

# Variables
BINARY_NAME=main.exe
MODEL_PATH=model.onnx
PORT=9000

# Detect OS for proper commands
ifeq ($(OS),Windows_NT)
	RM = cmd /C del /Q
	BINARY_NAME = main.exe
else
	RM = rm -f
	BINARY_NAME = main
endif

# Default target
.PHONY: all
all: build

# Build the engine
.PHONY: build
build:
	go build -o $(BINARY_NAME)

# Build and run with ONNX model
.PHONY: run
run: build
	./$(BINARY_NAME) --model=$(MODEL_PATH) --port=$(PORT)

# Run with custom model path
.PHONY: run-model
run-model: build
	./$(BINARY_NAME) --model=$(model) --port=$(PORT)

# Run in HTTP mode (without ONNX)
.PHONY: run-http
run-http: build
	./$(BINARY_NAME) --http --port=$(PORT)

# Clean build artifacts
.PHONY: clean
clean:
	-$(RM) $(BINARY_NAME)
	go clean

# Install dependencies
.PHONY: deps
deps:
	go mod download
	go mod tidy

# Test the engine
.PHONY: test
test:
	go test ./...

# Run with verbose logging
.PHONY: run-verbose
run-verbose: build
	./$(BINARY_NAME) --model=$(MODEL_PATH) --port=$(PORT) -v

# Build for production (with optimizations)
.PHONY: build-prod
build-prod:
	go build -ldflags="-s -w" -o $(BINARY_NAME)

# Quick rebuild (no clean)
.PHONY: rebuild
rebuild: clean build

# Help command
.PHONY: help
help:
	@echo "Available commands:"
	@echo "  make build       - Build the engine"
	@echo "  make run         - Build and run with default model"
	@echo "  make run-model   - Build and run with custom model (usage: make run-model model=path/to/model.onnx)"
	@echo "  make run-http    - Build and run in HTTP mode"
	@echo "  make clean       - Remove build artifacts"
	@echo "  make deps        - Install/update dependencies"
	@echo "  make test        - Run tests"
	@echo "  make rebuild     - Clean and rebuild"
	@echo "  make build-prod  - Build optimized production binary"
	@echo "  make help        - Show this help message"