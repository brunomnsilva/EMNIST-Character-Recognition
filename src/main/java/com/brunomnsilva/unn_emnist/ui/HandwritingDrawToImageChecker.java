package com.brunomnsilva.unn_emnist.ui;

import com.brunomnsilva.neuralnetworks.view.GenericWindow;

import java.util.function.Consumer;

/**
 * Demo program to visualize the converted image from the HandwritingDrawPanel.
 *
 * @author brunomnsilva
 */
public class HandwritingDrawToImageChecker {
    public static void main(String[] args) {

        Consumer<double[]> callback = data -> {
            GrayscaleImagePanel imagePanel = new GrayscaleImagePanel(data, 28, 28);
            GenericWindow window = GenericWindow.horizontalLayout("Conversion Result", imagePanel);
            window.setVisible(true);
        };

        final HandwritingDrawPanel drawPanel = new HandwritingDrawPanel(400, 400, callback);
        GenericWindow window = GenericWindow.horizontalLayout("Draw something!", drawPanel);
        window.exitOnClose();
        window.setVisible(true);
    }
}
