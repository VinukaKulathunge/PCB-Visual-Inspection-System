import cv2, numpy as np

grey = np.full((400, 600), 30, np.uint8)          # dark background
for y in [80, 160, 240, 320]:
    grey[y-6:y+6, 50:550] = 110                   # wiring tracks
for x in [80, 160, 240, 320, 400, 480]:
    grey[50:350, x-5:x+5] = 110
    for y in [80, 160, 240, 320]:
        cv2.circle(grey, (x, y), 14, 175, -1)     # soldering pads
        cv2.circle(grey, (x, y), 7, 30, -1)       # holes

template = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

# Add defects for test image
test_grey = grey.copy()
cv2.circle(test_grey, (200, 200), 12, 115, -1)    # spurious copper
test_grey[74:86, 260:310] = 30                    # open segment (missing conductor)
test = cv2.cvtColor(test_grey, cv2.COLOR_GRAY2BGR)

cv2.imwrite("template.jpg", template)
cv2.imwrite("test.jpg", test)
print("Generated synthetic test and template images.")
