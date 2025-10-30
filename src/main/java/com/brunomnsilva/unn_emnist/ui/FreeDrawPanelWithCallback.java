package com.brunomnsilva.unn_emnist.ui;

import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.unn_emnist.utils.ImageUtilities;

import javax.swing.*;
import java.awt.*;
import java.awt.event.*;

import java.util.function.Consumer;
import java.awt.image.BufferedImage;


public class FreeDrawPanelWithCallback extends JPanel {

    private static final int STROKE_WIDTH = 12;

    private final BufferedImage canvas;
    private final Graphics2D g2;
    private int lastX, lastY;
    private final Consumer<double[]> callback;

    public FreeDrawPanelWithCallback(int width, int height, Consumer<double[]> callback) {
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

    private void processDrawing() {
        // Perform EMNIST conversion
        BufferedImage converted = ImageUtilities.processEMNISTPipeline(canvas);

        // Convert to array format
        double[] data = ImageUtilities.imageToDoubleArray(converted);
        callback.accept(data);
    }

    private void eraseCanvas() {
        g2.setComposite(AlphaComposite.Clear);
        g2.fillRect(0, 0, canvas.getWidth(), canvas.getHeight());
        g2.setComposite(AlphaComposite.SrcOver);
        g2.setColor(Color.WHITE); // Reset drawing color
        repaint();
    }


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

            FreeDrawPanelWithCallback drawPanel = new FreeDrawPanelWithCallback(400, 400, callback);
            GenericWindow window = GenericWindow.horizontalLayout("Draw something!", drawPanel);
            window.exitOnClose();
            window.setVisible(true);
        });
    }
}
