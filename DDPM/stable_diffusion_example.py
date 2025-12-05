from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

model_id = "sd-dreambooth-library/mr-potato-head"
pipe = StableDiffusionPipeline.from_pretrained(model_id)

prompt = "an abstract oil painting of sks mr potato head by picasso"
image = pipe(prompt,num_inference_steps=50,guidance_scale=7.5).images[0]

plt.figure(figsize=(8, 8))
plt.imshow(image)
plt.axis("off")
plt.show()

image.save("result/mr-potato-head.png")
print("图片已保存为result/mr-potato-head.png")
