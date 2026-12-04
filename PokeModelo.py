import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

IMG_SIZE = 128

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),    # resize de imágenes
    transforms.ToTensor(),                      # convertimos la imagen a tensor
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))      # normalizamos el tensor entre -1 y 1
])

dataset = datasets.ImageFolder(
    root="./pokemon_dataset/pokemon_survivors",
    transform=transform
)

num_classes = len(dataset.classes)
print("Clases:", dataset.classes)

train_size = int(0.8 * len(dataset))

test_size = len(dataset) - train_size

train_data, test_data = random_split(       # generación aleatoria de batch de entrenamiento y prueb<   
    dataset, [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

class ConvNet(nn.Module):
    def __init__(self, num_classes, img_size=64, in_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2)
        reduced = img_size // 4
        self.fc1 = nn.Linear(32 * reduced * reduced, 120)
        self.fc2 = nn.Linear(120, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))    # pool de convolución 1
        x = self.pool(F.relu(self.conv2(x)))    # pool de convolución 2
        x = x.view(x.size(0), -1)               # linealizamos el tensor para que sea (batch size, valores de imagen)
        x = F.relu(self.fc1(x))                 # rectified linear unit (cota de negativos)
        x = self.fc2(x)                         # salida
        return x


model = ConvNet(num_classes, img_size=IMG_SIZE, in_channels=3)

criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=0.001)    # optimizador que ajusta los parámetros con un learning rate


"""
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()              # borra gradientes del lote anterior
        outputs = model(images)            # predicción
        loss = criterion(outputs, labels)  # cuánto se equivocó
        loss.backward()                    # calcula el gradiente de cada peso
        optimizer.step()                   # Adam mueve los pesos para reducir la pérdida
        running_loss += loss.item()        # perdida media de cada época
    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}')

model.eval()
correct, total = 0, 0
with torch.no_grad():                                       # sin historial de operaciones pq no vamos a entrenar
    for images, labels in test_loader:
        outputs = model(images)                             # generamos las salidas
        _, predicted = torch.max(outputs, 1)                # cogemos la salida más alta (más probable) de las clases
        total += labels.size(0)                             # coger nº imágenes del lote
        correct += (predicted == labels).sum().item()       # cuenta los aciertos para cada imagen del batch
print(f'Precisión en prueba: {100 * correct / total:.2f}%')
"""
def evaluar(loader):
    """Devuelve (pérdida media, precisión en %)."""
    model.eval()
    suma_loss, aciertos, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            suma_loss += criterion(outputs, labels).item() * labels.size(0)
            aciertos += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return suma_loss / total, 100 * aciertos / total


epochs = 10
pasos, test_loss, test_acc = [], [], []

for epoch in range(epochs):
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader, start=1):
        model.train()                      # evaluar() lo deja en modo eval
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # Medimos en prueba tras cada lote
        l, a = evaluar(test_loader)
        pasos.append(epoch + i / len(train_loader))   # posición en épocas
        test_loss.append(l)
        test_acc.append(a)

    print(f'Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}, '
          f'Test: {test_acc[-1]:.2f}%')

print(f'Precisión en prueba: {test_acc[-1]:.2f}%')


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

ax1.plot(pasos, test_acc, marker='o', markersize=4)
ax1.set_title('Evolución en el conjunto de prueba')
ax1.set_ylabel('Precisión (%)')

ax2.plot(pasos, test_loss, marker='o', markersize=4, color='tab:red')
ax2.set_ylabel('Pérdida')
ax2.set_xlabel('Época')

n = len(train_loader)
for i in range(n - 1, len(pasos), n):
    ax1.annotate(f'{test_acc[i]:.1f}%', (pasos[i], test_acc[i]),
                 textcoords='offset points', xytext=(0, 8), ha='center')

for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('evolucion_prueba.png', dpi=150)
plt.show()