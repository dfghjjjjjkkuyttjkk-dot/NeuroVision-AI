import cv2
import numpy as np

def process_and_segment_mri(image_path_or_array):
    # 1. قراءة الصورة
    if isinstance(image_path_or_array, str):
        img = cv2.imread(image_path_or_array)
    else:
        img = image_path_or_array

    # توحيد الحجم إلى 256x256 بكسل
    img_resized = cv2.resize(img, (256, 256))
    
    # 2. التحويل إلى الصورة الرمادية
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    # 3. إزالة التشويش باستخدام الفلتر الغاوسي
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 4. تطبيق العتبة لعزل المناطق الساطعة (الورم)
    _, thresh = cv2.threshold(blurred, 155, 255, cv2.THRESH_BINARY)
    
    # 5. العمليات المورفولوجية لتنظيف الضوضاء
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(thresh, kernel, iterations=2)
    cleaned = cv2.dilate(eroded, kernel, iterations=2)
    
    # 6. اكتشاف الحدود الخارجية للورم ورسمها
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result_img = img_resized.copy()
    tumor_area_pixels = 0
    
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area > 150:
            tumor_area_pixels = int(area)
            cv2.drawContours(result_img, [largest_contour], -1, (0, 0, 255), 2)
            x, y, w, h = cv2.boundingRect(largest_contour)
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    tumor_percentage = round((tumor_area_pixels / (256 * 256)) * 100, 2)
    
    return {
        "original": img_resized,
        "gray": gray,
        "blurred": blurred,
        "segmented": cleaned,
        "final_result": result_img,
        "area_pixels": tumor_area_pixels,
        "percentage": tumor_percentage
    }

if __name__ == "__main__":
    test_image = "yes/Y99.JPG"
    try:
        output = process_and_segment_mri(test_image)
        print(f"تمت المعالجة بنجاح! مساحة الورم: {output['area_pixels']} بكسل ({output['percentage']}%)")
        
        cv2.imshow("Original MRI", output["original"])
        cv2.imshow("Segmented Tumor", output["segmented"])
        cv2.imshow("Final Detection", output["final_result"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print("تأكدي من مسار الصورة التجريبية:", e)