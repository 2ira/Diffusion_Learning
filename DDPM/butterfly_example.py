from diffusers import DDPMPipeline
from import_func import make_grid
import torch
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the butterfly pipeline
butterfly_pipeline = DDPMPipeline.from_pretrained("johnowhitaker/ddpm-butterflies-32px").to(device)

# Create 8 images
images = butterfly_pipeline(batch_size=8)
plt.figure(figsize=(8, 8))
plt.imshow(image)
plt.axis("off")
plt.show()

image.save("result/butterfly_example.png")
print("图片已保存为result/butterfly_example.png")

# View the result
make_grid(images)