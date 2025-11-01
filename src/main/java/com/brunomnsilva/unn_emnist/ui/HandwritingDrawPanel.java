package com.brunomnsilva.unn_emnist.ui;

import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.unn_emnist.utils.ImageUtilities;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;

import java.util.function.Consumer;
import java.awt.image.BufferedImage;


/**
 * Simple drawing panel for freehand input, intended for quick testing
 * of EMNIST-style preprocessing and digit recognition.
 * <p>
 * Users can draw with the mouse, clear the canvas, and process the
 * drawing to generate a normalized 28×28 double array sent to a callback.
 * </p>
 *
 * @author brunomnsilva
 */
public class HandwritingDrawPanel extends JPanel {

    private static final int STROKE_WIDTH = 12;

    private final BufferedImage canvas;
    private final Graphics2D g2;
    private int lastX, lastY;
    private final Consumer<double[]> callback;

    /**
     * Creates a new drawing panel with the given size and callback.
     *
     * @param width panel width in pixels
     * @param height panel height in pixels
     * @param callback function to receive the processed 28×28 image data
     */
    public HandwritingDrawPanel(int width, int height, Consumer<double[]> callback) {
        this.callback = callback;
        setPreferredSize(new Dimension(width, height));
        canvas = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        g2 = canvas.createGraphics();
        g2.setColor(Color.WHITE);
        g2.setStroke(new BasicStroke(STROKE_WIDTH));
        setBackground(Color.BLACK);

        MouseAdapter mouseAdapter = new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent e) {
                lastX = e.getX();
                lastY = e.getY();
            }

            @Override
            public void mouseDragged(MouseEvent e) {
                int x = e.getX();
                int y = e.getY();
                g2.drawLine(lastX, lastY, x, y);
                lastX = x;
                lastY = y;
                repaint();
            }
        };

        addMouseListener(mouseAdapter);
        addMouseMotionListener(mouseAdapter);

        initComponents();
    }

    /** Initializes UI buttons for erasing and processing the drawing. */
    private void initComponents() {
        // Panel for buttons
        JPanel buttonPanel = new JPanel();
        JButton processButton = new JButton("Process Drawing");
        processButton.addActionListener(e -> processDrawing());

        JButton eraseButton = new JButton("Erase");
        eraseButton.addActionListener(e -> eraseCanvas());

        buttonPanel.add(processButton);
        buttonPanel.add(eraseButton);

        setLayout(new BorderLayout());
        add(buttonPanel, BorderLayout.SOUTH);
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        g.drawImage(canvas, 0, 0, null);
    }

    /** Converts the drawing, processes it, and calls the callback. */
    private void processDrawing() {
        // Perform EMNIST conversion
        BufferedImage converted = ImageUtilities.applyEMNISTConversion(canvas);

        // Convert to array format
        double[] data = ImageUtilities.imageToDoubleArray(converted);
        callback.accept(data);
    }

    /** Clears the canvas for a new drawing. */
    private void eraseCanvas() {
        g2.setComposite(AlphaComposite.Clear);
        g2.fillRect(0, 0, canvas.getWidth(), canvas.getHeight());
        g2.setComposite(AlphaComposite.SrcOver);
        g2.setColor(Color.WHITE); // Reset drawing color
        repaint();
    }


    /**
     * Launches a standalone test window containing a {@code HandwritingDrawPanel}
     * for demonstration purposes. The example callback prints the first few pixel
     * values from the processed image to the console.
     *
     * @param args command-line arguments (not used)
     */
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {

            // Example callback function
            Consumer<double[]> callback = data -> {
                System.out.println("Array length: " + data.length);
                for (int i = 0; i < 10; i++) {
                    System.out.printf("%.2f ", data[i]);
                }
                System.out.println("...");
            };

            HandwritingDrawPanel drawPanel = new HandwritingDrawPanel(400, 400, callback);
            GenericWindow window = GenericWindow.horizontalLayout("Draw something!", drawPanel);
            window.exitOnClose();
            window.setVisible(true);
        });
    }
}
