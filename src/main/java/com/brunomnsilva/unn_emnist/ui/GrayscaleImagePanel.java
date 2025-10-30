package com.brunomnsilva.unn_emnist.ui;

import com.brunomnsilva.unn_emnist.utils.ImageUtilities;

import javax.swing.*;
import java.awt.*;
import java.awt.image.BufferedImage;

/**
 * A panel that displays a grayscale image from pixel data.
 *
 * @author brunomnsilva
 */
public class GrayscaleImagePanel extends JPanel {

    private final BufferedImage image;

    /**
     * Creates a new panel.
     * @param pixels array of double values [0,1] representing pixel intensities
     * @param width image width
     * @param height image height
     */
    public GrayscaleImagePanel(double[] pixels, int width, int height) {
        // Convert pixel data to image
        image = ImageUtilities.doubleArrayToImage(pixels, width, height);

        // Scale up the panel for better visibility
        setPreferredSize(new Dimension(width * 10, height * 10));

        /*
        // Save the image as PNG, for testing purposes
        try {
            ImageIO.write(image, "png", new File("dataset/digits/mnist_output.png"));
            System.out.println("Saved MNIST image as mnist_output.png");
        } catch (IOException e) {
            e.printStackTrace();
        }
        */
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        // scale image to fill panel
        g.drawImage(image, 0, 0, getWidth(), getHeight(), null);
    }
}
