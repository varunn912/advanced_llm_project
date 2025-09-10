# Configuration file for model hyperparameters
class ModelConfig:
    # Model architecture
    VOCAB_SIZE = None  # Will be set based on dataset
    EMBEDDING_DIM = 512
    HIDDEN_DIM = 2048
    NUM_HEADS = 8
    NUM_LAYERS = 6
    MAX_SEQ_LEN = 512
    DROPOUT_RATE = 0.1
    
    # Training hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 200
    WARMUP_STEPS = 1000
    WEIGHT_DECAY = 0.01
    GRADIENT_CLIP = 1.0
    
    # Paths
    DATA_PATH = "data/dataset.txt"
    MODEL_SAVE_PATH = "checkpoints/advanced_llm_model.pth"
    LOG_DIR = "logs"
    
    # Evaluation
    EVAL_INTERVAL = 10
    SAVE_INTERVAL = 50
    
    # Generation parameters
    TEMPERATURE = 0.8
    TOP_K = 50
    TOP_P = 0.9
    MAX_GEN_LENGTH = 100
