import cv2

cap = cv2.VideoCapture("test_video.mp4")

# bộ tách nền
fgbg = cv2.createBackgroundSubtractorMOG2()

line_right = 350
line_left = 400

count_left = 0
count_right = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape

    # tách chuyển động
    fgmask = fgbg.apply(frame)

    # xử lý nhiễu
    blur = cv2.GaussianBlur(fgmask,(5,5),0)
    _, thresh = cv2.threshold(blur,200,255,cv2.THRESH_BINARY)

    # tìm contour
    contours,_ = cv2.findContours(thresh,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 500:

            x,y,w,h = cv2.boundingRect(cnt)

            cx = int(x + w/2)
            cy = int(y + h/2)

            #  khung 
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            #  car 
            cv2.putText(frame,"car",(x-40,y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,(0,255,0),2)

            # tâm
            cv2.circle(frame,(cx,cy),4,(255,0,0),-1)

            
            if cx < width//2:
                if line_left-5 < cy < line_left+5:
                    count_left += 1

            
            else:
                if line_right-5 < cy < line_right+5:
                    count_right += 1

    
    cv2.line(frame,(0,line_left),(width//2,line_left),(0,0,255),3)
    cv2.line(frame,(width//2,line_right),(width,line_right),(0,0,255),3)

    # hiển thị số xe
    cv2.putText(frame,f"Left: {count_left}",(50,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,f"Right: {count_right}",(50,100),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    cv2.imshow("Vehicle Detection",frame)
    cv2.imshow("Mask",thresh)

    if cv2.waitKey(30) == 27:
        break

cap.release()
cv2.destroyAllWindows()