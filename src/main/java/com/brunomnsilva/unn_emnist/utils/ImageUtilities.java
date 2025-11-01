package com.brunomnsilva.unn_emnist.utils;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.awt.image.BufferedImageOp;
import java.awt.image.ConvolveOp;
import java.awt.image.Kernel;

/**
 * A collection of utility methods for processing and converting images,
 * particularly for preparing handwritten character data following the
 * EMNIST/MNIST preprocessing pipeline.
 * <p>
 * This class provides tools to:
 * <ul>
 *   <li>Apply the EMNIST-style normalization and resizing pipeline</li>
 *   <li>Convert grayscale pixel arrays to {@link BufferedImage}</li>
 *   <li>Convert images back into normalized pixel arrays</li>
 * </ul>
 * </p>
 *
 * @author brunomnsilva
 */
public class ImageUtilities {

    /**
     * Applies the EMNIST image preprocessing pipeline as described in
     * the paper
     * <a href="https://arxiv.org/pdf/1702.05373v1" target="_blank">
     * "EMNIST: an extension of MNIST to handwritten letters"</a>.
     * <p>
     * This method performs the following steps:
     * <ol>
     *   <li>Applies a Gaussian blur to smooth the input image</li>
     *   <li>Determines the bounding box of the handwritten region</li>
     *   <li>Centers the cropped region in a square frame with a border</li>
     *   <li>Scales the result to a 28×28 pixel image (MNIST format)</li>
     * </ol>
     * </p>
     *
     * @param img the input {@link BufferedImage}, ideally square in aspect ratio
     * @return a 28×28 preprocessed image suitable for EMNIST/MNIST networks
     */
    public static BufferedImage applyEMNISTConversion(BufferedImage img) {
        // === MNIST pipeline from paper:
        // https://arxiv.org/pdf/1702.05373v1

        // Gaussian blur
        float[] kernel = {
                1/16f, 2/16f, 1/16f,
                2/16f, 4/16f, 2/16f,
                1/16f, 2/16f, 1/16f
        };
        BufferedImageOp op = new ConvolveOp(new Kernel(3, 3, kernel));
        BufferedImage convoluted = op.filter(img, null);

        // Bounding box of drawing
        int minX = convoluted.getWidth(), minY = convoluted.getHeight();
        int maxX = 0, maxY = 0;

        for (int y = 0; y < convoluted.getHeight(); y++) {
            for (int x = 0; x < convoluted.getWidth(); x++) {
                int rgb = convoluted.getRGB(x, y) & 0xFFFFFF;
                if (rgb != 0) { // non-black pixel
                    minX = Math.min(minX, x);
                    maxX = Math.max(maxX, x);
                    minY = Math.min(minY, y);
                    maxY = Math.max(maxY, y);
                }
            }
        }
        BufferedImage roi = convoluted.getSubimage(minX, minY, maxX - minX + 1, maxY - minY + 1);

        // Centering in Square Frame
        // Add 2px border
        int border = 2;
        int size = Math.max(roi.getWidth(), roi.getHeight()) + 2 * border;
        BufferedImage squared = new BufferedImage(size, size, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = squared.createGraphics();

        // Fill background (border color)
        g.setColor(Color.BLACK);
        g.fillRect(0, 0, size, size);

        // Draw ROI centered
        int offsetX = (size - roi.getWidth()) / 2;
        int offsetY = (size - roi.getHeight()) / 2;
        g.drawImage(roi, offsetX, offsetY, null);
        g.dispose();

        // Scale to 28x28
        BufferedImage scaled = new BufferedImage(28, 28, BufferedImage.TYPE_INT_ARGB);
        g = scaled.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
        g.drawImage(squared, 0, 0, 28, 28, null);
        g.dispose();

        return scaled;
    }

    /**
     * Converts an array of grayscale pixel values into a {@link BufferedImage}. 🌈
     * <p>
     * The pixel values should be normalized doubles in the range [0, 1],
     * where 0 represents black and 1 represents white.
     * </p>
     *
     * @param pixels the pixel data array (length = width × height)
     * @param width  the image width
     * @param height the image height
     * @return a grayscale {@link BufferedImage} representation of the input pixel array
     * @throws IllegalArgumentException if {@code pixels.length != width × height}
     */
    public static BufferedImage doubleArrayToImage(double[] pixels, int width, int height) {
        if (pixels.length != width * height) {
            throw new IllegalArgumentException("Pixel array length does not match width x height.");
        }

        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);

        for (int index = 0; index < pixels.length; index++) {
            int y = index % width;
            int x = index / width;

            int gray = (int) (Math.max(0, Math.min(1, pixels[index])) * 255);
            int rgb = (gray << 16) | (gray << 8) | gray;

            image.setRGB(x, y, rgb);
        }

        return image;
    }

    /**
     * Converts a grayscale {@link BufferedImage} into a double array of
     * normalized pixel values. 🎨
     * <p>
     * Each pixel is converted to a grayscale intensity using the
     * luminosity method:
     * <pre>
     * gray = 0.299 * R + 0.587 * G + 0.114 * B
     * </pre>
     * Values are normalized to [0, 1], where 0 = black and 1 = white.
     * </p>
     *
     * @param img the input image to convert (must not be {@code null})
     * @return a double array of grayscale pixel intensities
     * @throws IllegalArgumentException if {@code img} is {@code null}
     */
    public static double[] imageToDoubleArray(BufferedImage img) {
        if (img == null) {
            throw new IllegalArgumentException("Image cannot be null.");
        }

        int w = img.getWidth();
        int h = img.getHeight();
        double[] array = new double[w * h];

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int rgb = img.getRGB(x, y);
                int alpha = (rgb >> 24) & 0xff;
                int red = (rgb >> 16) & 0xff;
                int green = (rgb >> 8) & 0xff;
                int blue = rgb & 0xff;

                // Convert to grayscale (0=black, 1=white)
                double gray = (0.299 * red + 0.587 * green + 0.114 * blue) / 255.0;
                gray = gray * (alpha / 255.0);
                array[x * w + y] = gray;
            }
        }

        return array;
    }

}
