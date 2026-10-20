import cv2

# Index 0 for iPhone camera (or 1 for built-in webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
  print("Cannot open camera")
  exit()

while True:
  ret, frame = cap.read()
  if not ret:
    print("Can't receive frame. Exiting ...")
    break

  cv2.imshow("iPhone Camera", frame)

  if cv2.waitKey(1) == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()
