// Jak OpenCV (modules/imgcodecs/src/grfmt_jpeg.cpp, JpegEncoder::write): jpeg_set_defaults, jakość z ograniczeniem do baseline,
// wejście BGR (JCS_EXT_BGR) albo szarość, bez progresji i optymalizacji Huffmana, próbkowanie domyślne (4:2:0).
#include <stdio.h>
#include <setjmp.h>
#include "jpeglib.h"
#include "jpeg_io.h"

struct err { struct jpeg_error_mgr pub; jmp_buf jb; };
static void on_error(j_common_ptr c) { longjmp(((struct err *)c->err)->jb, 1); }

int lsp_write_jpeg(const char *path, const unsigned char *px, int w, int h, int channels, int quality) {
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    struct jpeg_compress_struct ci; struct err e;
    ci.err = jpeg_std_error(&e.pub); e.pub.error_exit = on_error;
    if (setjmp(e.jb)) { jpeg_destroy_compress(&ci); fclose(f); return 2; }
    jpeg_create_compress(&ci); jpeg_stdio_dest(&ci, f);
    ci.image_width = w; ci.image_height = h; ci.input_components = channels;
    ci.in_color_space = channels > 1 ? JCS_EXT_BGR : JCS_GRAYSCALE;
    jpeg_set_defaults(&ci);
    ci.restart_interval = 0;
    jpeg_set_quality(&ci, quality, TRUE);
    jpeg_start_compress(&ci, TRUE);
    while (ci.next_scanline < ci.image_height) {
        JSAMPROW row = (JSAMPROW)(px + (size_t)ci.next_scanline * w * channels);
        jpeg_write_scanlines(&ci, &row, 1);
    }
    jpeg_finish_compress(&ci); jpeg_destroy_compress(&ci); fclose(f);
    return 0;
}
