import cv2 as cv
import sys
img = cv.imread("image.jpeg")

cv.imshow("WINDOW", img)

# Wait until a key is pressed
cv.waitKey(0)

# Close all OpenCV windows
cv.destroyAllWindows()

# Resize
resized = cv.resize(img, (300, 300))

# Convert to grayscale
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Save image
cv.imwrite("gray.jpg", gray)