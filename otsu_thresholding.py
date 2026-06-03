import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def process_and_plot(image_path, title):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Gagal baca: {image_path}")
        return

    img = cv2.resize(img, (400, 400))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh_val, mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask = cv2.bitwise_not(mask)

    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        new_mask = np.zeros_like(mask)
        cv2.drawContours(new_mask, [largest], -1, 255, -1)
        mask = new_mask

    masked = cv2.bitwise_and(img, img, mask=mask)

    hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)

    h = hsv[:, :, 0][mask == 255]
    s = hsv[:, :, 1][mask == 255]
    v = hsv[:, :, 2][mask == 255]

    if len(h) == 0:
        h_mean, s_mean, v_mean = 0, 0, 0
    else:
        h_mean = np.mean(h)
        s_mean = np.mean(s)
        v_mean = np.mean(v)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(
        f"{title}\nHSV Mean: H={h_mean:.2f}, S={s_mean:.2f}, V={v_mean:.2f}",
        fontsize=12
    )

    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Before")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(mask, cmap='gray')
    plt.title(f"Otsu (T={thresh_val:.2f})")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(cv2.cvtColor(masked, cv2.COLOR_BGR2RGB))
    plt.title("After (Final Segmentation)")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.plot(hist)
    plt.axvline(x=thresh_val, linestyle='--')
    plt.title("Histogram")

    plt.tight_layout()
    plt.show()

folder_mentah = Path(r"C:\Users\Jeffrey N M\Documents\Python\mentah")
folder_matang = Path(r"C:\Users\Jeffrey N M\Documents\Python\matang")

images_mentah = sorted(folder_mentah.glob("*.*"))[:10]
images_matang = sorted(folder_matang.glob("*.*"))[:10]

print("Jumlah mentah:", len(images_mentah))
print("Jumlah matang:", len(images_matang))

for i, img_path in enumerate(images_mentah):
    print(f"Processing mentah {i+1}: {img_path}")
    process_and_plot(img_path, f"MENTAH #{i+1}")

# OUTPUT MATANG
for i, img_path in enumerate(images_matang):
    print(f"Processing matang {i+1}: {img_path}")
    process_and_plot(img_path, f"MATANG #{i+1}")