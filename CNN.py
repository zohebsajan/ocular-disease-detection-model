import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder
import timm
from tqdm import tqdm
import json

# ==========================
# CONFIG
# ==========================
# First, let's check what paths exist and fix the DATA_DIR
BASE_DIR = r'C:\Users\mzohe\Documents\Zoheb\Capstone\Dataset-2\Test_Train'

# Check what directories exist
print("Available directories in base path:")
if os.path.exists(BASE_DIR):
    for item in os.listdir(BASE_DIR):
        item_path = os.path.join(BASE_DIR, item)
        if os.path.isdir(item_path):
            print(f"  📁 {item}")
            # Check subdirectories
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                if os.path.isdir(subitem_path):
                    print(f"    📁 {subitem}")
else:
    print(f"Base directory doesn't exist: {BASE_DIR}")

# Try different possible paths
possible_paths = [
    os.path.join(BASE_DIR, 'test-train', 'train'),  # Based on your structure
    os.path.join(BASE_DIR, 'test-train', 'train', 'Augmented_Dataset'),
    os.path.join(BASE_DIR, 'train', 'Augmented_Dataset'),
    os.path.join(BASE_DIR, 'train'),
    os.path.join(BASE_DIR, 'Augmented_Dataset'),
    os.path.join(BASE_DIR, 'test-train')  # If classes are directly in test-train
]

DATA_DIR = None
for path in possible_paths:
    if os.path.exists(path):
        # Check if it contains subdirectories (class folders) and exclude system folders
        subdirs = [d for d in os.listdir(path) 
                  if os.path.isdir(os.path.join(path, d)) 
                  and d not in ['checkpoints', '__pycache__', '.git', '.venv', 'Scripts']]
        
        # Check if any subdirectory contains image files
        valid_class_dirs = []
        for subdir in subdirs:
            subdir_path = os.path.join(path, subdir)
            image_files = [f for f in os.listdir(subdir_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'))]
            if image_files:
                valid_class_dirs.append(subdir)
        
        if valid_class_dirs:
            DATA_DIR = path
            print(f"✅ Found valid dataset directory: {DATA_DIR}")
            print(f"Valid classes found: {valid_class_dirs}")
            print(f"Total classes: {len(valid_class_dirs)}")
            
            # Show sample count for each class
            for class_name in valid_class_dirs:
                class_path = os.path.join(path, class_name)
                image_count = len([f for f in os.listdir(class_path) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'))])
                print(f"   📂 {class_name}: {image_count} images")
            break

if DATA_DIR is None:
    raise FileNotFoundError("Could not find a valid dataset directory with class folders")

BATCH_SIZE = 16
IMG_SIZE = 300  # EfficientNetB3 uses 300x300
EPOCHS = 20
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ==========================
# CHECKPOINT CONFIGURATION
# ==========================
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "training_checkpoint.pth")
BEST_MODEL_PATH = "best_efficientnet_b3_eyes.pth"
TRAINING_LOG_PATH = "training_log.json"

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================
# CHECKPOINT FUNCTIONS
# ==========================
def save_checkpoint(epoch, model, optimizer, best_val_acc, train_acc, val_acc, loss, training_history):
    """Save training checkpoint with dataset info"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_acc': best_val_acc,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'loss': loss,
        'training_history': training_history,
        'num_classes': model.classifier.out_features,  # Save class count
        'dataset_path': DATA_DIR,  # Save dataset path
        'class_names': dataset.classes if 'dataset' in globals() else None  # Save class names
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"💾 Checkpoint saved at epoch {epoch+1} ({checkpoint['num_classes']} classes)")

def load_checkpoint(model, optimizer):
    """Load training checkpoint with class mismatch handling"""
    if os.path.exists(CHECKPOINT_PATH):
        print("📂 Found existing checkpoint, loading...")
        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
            
            # Check if number of classes matches
            checkpoint_state = checkpoint['model_state_dict']
            current_classes = model.classifier.out_features
            
            # Get checkpoint classes from classifier layer
            if 'classifier.weight' in checkpoint_state:
                checkpoint_classes = checkpoint_state['classifier.weight'].shape[0]
                
                print(f"🔍 Class comparison:")
                print(f"   Current dataset: {current_classes} classes")
                print(f"   Checkpoint: {checkpoint_classes} classes")
                
                if current_classes != checkpoint_classes:
                    print(f"⚠️  Class count mismatch detected!")
                    
                    # Ask user what to do
                    print(f"\n📋 Options:")
                    print(f"1. Start fresh training (recommended for different datasets)")
                    print(f"2. Try to adapt checkpoint (experimental)")
                    print(f"3. Delete checkpoint and start fresh")
                    
                    choice = input(f"\n👉 Choose option (1/2/3): ").strip()
                    
                    if choice == '2':
                        print(f"🔄 Attempting to adapt checkpoint...")
                        # Remove classifier layers from checkpoint
                        adapted_state = {k: v for k, v in checkpoint_state.items() 
                                       if not k.startswith('classifier')}
                        
                        # Load everything except classifier
                        model.load_state_dict(adapted_state, strict=False)
                        print(f"✅ Partial checkpoint loaded (features only)")
                        print(f"🆕 Classifier layer will be trained from scratch")
                        
                        # Don't load optimizer state as it might be incompatible
                        start_epoch = 0  # Start fresh for safety
                        best_val_acc = 0.0
                        training_history = []
                        
                        return start_epoch, best_val_acc, training_history
                        
                    elif choice == '3':
                        print(f"🗑️ Deleting incompatible checkpoint...")
                        os.remove(CHECKPOINT_PATH)
                        print(f"✅ Checkpoint deleted. Starting fresh training.")
                        return 0, 0.0, []
                    
                    else:  # choice == '1' or invalid
                        print(f"🆕 Starting fresh training with current dataset")
                        return 0, 0.0, []
            
            # If classes match, load normally
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint['best_val_acc']
            training_history = checkpoint.get('training_history', [])
            
            print(f"✅ Checkpoint loaded successfully!")
            print(f"🔄 Resuming from epoch {start_epoch}")
            print(f"📊 Best validation accuracy so far: {best_val_acc:.4f}")
            return start_epoch, best_val_acc, training_history
            
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            print(f"🆕 Starting fresh training")
            return 0, 0.0, []
    else:
        print("🆕 No checkpoint found, starting fresh training")
        return 0, 0.0, []

def save_training_log(training_history):
    """Save training history to JSON file"""
    with open(TRAINING_LOG_PATH, 'w') as f:
        json.dump(training_history, f, indent=2)

# ==========================
# TRANSFORMS
# ==========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),  # EfficientNet expects 3 channels
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

# ==========================
# DATA LOADING
# ==========================
try:
    dataset = ImageFolder(root=DATA_DIR, transform=transform)
    print(f"Dataset loaded successfully!")
    print(f"Number of classes: {len(dataset.classes)}")
    print(f"Classes: {dataset.classes}")
    print(f"Total samples: {len(dataset)}")
except Exception as e:
    print(f"Error loading dataset: {e}")
    raise

# Split into train and val (use same seed for consistency across runs)
torch.manual_seed(42)  # For reproducible splits
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

print(f"Training samples: {len(train_ds)}")
print(f"Validation samples: {len(val_ds)}")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ==========================
# MODEL SETUP: EfficientNet B3
# ==========================
model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=len(dataset.classes))
model.to(DEVICE)

print(f"Model loaded with {len(dataset.classes)} output classes")

# ==========================
# LOSS & OPTIMIZER
# ==========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================
# LOAD CHECKPOINT IF EXISTS
# ==========================
start_epoch, best_val_acc, training_history = load_checkpoint(model, optimizer)

# ==========================
# TRAINING LOOP WITH CHECKPOINTS
# ==========================
print(f"\n🚀 Starting/Resuming training from epoch {start_epoch + 1}")
print("⚠️  Training will save checkpoints every epoch - you can safely interrupt and resume!")

for epoch in range(start_epoch, EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    # Training phase
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Training"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    avg_loss = running_loss / len(train_loader)
    
    # Validation phase
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            val_correct += predicted.eq(labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total
    
    # Log epoch results
    epoch_results = {
        'epoch': epoch + 1,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'loss': avg_loss
    }
    training_history.append(epoch_results)
    
    print(f"\n📊 Epoch {epoch+1} Results:")
    print(f"   Loss: {avg_loss:.4f}")
    print(f"   Train Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"   Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print("✅ New best model saved!")
    
    # Save checkpoint after every epoch
    save_checkpoint(epoch, model, optimizer, best_val_acc, train_acc, val_acc, avg_loss, training_history)
    
    # Save training log
    save_training_log(training_history)
    
    # Early stopping check (optional)
    if len(training_history) > 5:
        recent_val_acc = [h['val_acc'] for h in training_history[-5:]]
        if all(acc <= best_val_acc - 0.01 for acc in recent_val_acc[-4:]):  # No improvement in last 4 epochs
            print("⚠️  Early stopping triggered - no improvement in validation accuracy")
            user_input = input("Continue training? (y/n): ").strip().lower()
            if user_input != 'y':
                print("🛑 Training stopped by user")
                break

print(f"\n✅ Training complete! Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

# ==========================
# CLEAN UP CHECKPOINT (OPTIONAL)
# ==========================
cleanup = input("\n🗑️  Delete checkpoint file? (training is complete) (y/n): ").strip().lower()
if cleanup == 'y':
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print("✅ Checkpoint file deleted")

# ==========================
# TESTING WITH USER INPUT (from previous version)
# ==========================
def test_single_image(model, image_path, transform, class_names, device):
    """Test a single image and return prediction"""
    from PIL import Image
    import torch.nn.functional as F
    
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        model.eval()
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        return predicted_class, confidence_score, probabilities.squeeze()
        
    except Exception as e:
        print(f"❌ Error processing image {image_path}: {e}")
        return None, None, None

# Load the best model for testing
print("\n" + "="*60)
print("🔬 DISEASE PREDICTION SYSTEM")
print("="*60)

if os.path.exists(BEST_MODEL_PATH):
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    print("✅ Best trained model loaded successfully!")
else:
    print("⚠️ Using current model (best model file not found)")

model.eval()

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

print(f"🎯 Available disease classes: {', '.join(dataset.classes)}")
print(f"📊 Model accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

def interactive_disease_prediction():
    """Interactive function to get user input and predict disease"""
    print("\n" + "="*60)
    print("🩺 INTERACTIVE DISEASE PREDICTION")
    print("="*60)
    
    while True:
        print("\n📁 Please choose an option:")
        print("1. Enter image path manually")
        print("2. Browse and select image file")
        print("3. Exit")
        
        choice = input("\n👉 Enter your choice (1/2/3): ").strip()
        
        if choice == '3':
            print("👋 Thank you for using the disease prediction system!")
            break
        elif choice in ['1', '2']:
            if choice == '1':
                image_path = input("\n📸 Enter the full path to your image: ").strip()
            else:
                print("\n📂 Please copy the full path of your image file and paste it below:")
                print("💡 Tip: Right-click on image → Copy as path (Windows)")
                image_path = input("📸 Image path: ").strip()
            
            image_path = image_path.replace('"', '')  # Remove quotes
            
            if not os.path.exists(image_path):
                print(f"❌ File not found: {image_path}")
                continue
            
            print(f"\n🔄 Analyzing image: {os.path.basename(image_path)}")
            print("⏳ Please wait...")
            
            predicted_disease, confidence, probabilities = test_single_image(
                model, image_path, test_transform, dataset.classes, DEVICE
            )
            
            if predicted_disease:
                print("\n" + "="*50)
                print("📋 DIAGNOSIS RESULTS")
                print("="*50)
                print(f"🎯 Predicted Disease: {predicted_disease}")
                print(f"📊 Confidence Level: {confidence:.4f} ({confidence*100:.2f}%)")
                
                if confidence >= 0.9:
                    print("✅ Very High Confidence")
                elif confidence >= 0.7:
                    print("🟡 High Confidence") 
                elif confidence >= 0.5:
                    print("🟠 Moderate Confidence")
                else:
                    print("🔴 Low Confidence - Please consult a medical professional")
                
                print(f"\n📈 All Predictions:")
                all_probs, all_indices = torch.sort(probabilities, descending=True)
                for i, (prob, idx) in enumerate(zip(all_probs, all_indices)):
                    disease = dataset.classes[idx]
                    percentage = prob.item() * 100
                    print(f"   {i+1}. {disease}: {percentage:.2f}%")
                
                print(f"\n⚠️  MEDICAL DISCLAIMER:")
                print(f"   This is an AI prediction for educational purposes only.")
                print(f"   Always consult with a qualified medical professional")
                print(f"   for proper diagnosis and treatment.")
            else:
                print("❌ Failed to process the image. Please check the file format.")
            
            print("\n" + "-"*50)
            another = input("🔄 Would you like to test another image? (y/n): ").strip().lower()
            if another not in ['y', 'yes']:
                print("👋 Thank you for using the disease prediction system!")
                break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")

# Start interactive prediction
interactive_disease_prediction()

print(f"\n✅ Session complete!")
print(f"📊 Final Model Summary:")
print(f"   • Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"   • Total Epochs Completed: {len(training_history)}")
print(f"   • Model File: {BEST_MODEL_PATH}")
print(f"   • Training Log: {TRAINING_LOG_PATH}") 