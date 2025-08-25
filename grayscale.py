import cv2

# Input & output paths
input_video = r"C:\Users\Hp\Downloads\face_clustering_pipeline\SVSC.mp4"
output_video = "grayscale_output.mp4"

# Open input video
cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print("❌ Could not open video")
    exit()

# Get video properties
reported_fps = cap.get(cv2.CAP_PROP_FPS)
frame_count  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ⚡ Compute correct FPS using total frames and duration
# (duration in seconds = video_length_in_minutes * 60)
# If your video is 5 min = 300 sec
duration_sec = 300 
true_fps = frame_count / duration_sec

print(f"Reported FPS: {reported_fps}")
print(f"Frame count: {frame_count}")
print(f"Calculated FPS: {true_fps}")

# Use the corrected FPS
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, true_fps, (width, height), isColor=False)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out.write(gray)

    # Preview (optional) – doesn’t affect saved file
    cv2.imshow("Grayscale Preview", gray)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Grayscale video saved as {output_video} at {true_fps:.2f} FPS")
