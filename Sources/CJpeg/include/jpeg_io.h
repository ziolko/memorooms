// Zapis JPEG przez API libjpeg (libjpeg-turbo) z ustawieniami jak cv2.imwrite - te same bajty pikseli co OpenCV w stage3.
#include <stddef.h>
int lsp_write_jpeg(const char *path, const unsigned char *px, int w, int h, int channels, int quality);
