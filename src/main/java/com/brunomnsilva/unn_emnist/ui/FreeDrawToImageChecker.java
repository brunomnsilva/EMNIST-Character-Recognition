package com.brunomnsilva.unn_emnist.ui;

import com.brunomnsilva.neuralnetworks.view.GenericWindow;

import java.util.function.Consumer;

/**
 * Debugging program to visually check the image conversion made to match the EMNIST conversion
 * described in the paper.
 *
 * @author brunomnsilva
 */
public class FreeDrawToImageChecker {
    public static void main(String[] args) {

        Consumer<double[]> callback = data -> {
            GrayscaleImagePanel imagePanel = new GrayscaleImagePanel(data, 28, 28);
            GenericWindow window = GenericWindow.horizontalLayout("Conversion Result", imagePanel);
            window.setVisible(true);
        };

        final FreeDrawPanelWithCallback drawPanel = new FreeDrawPanelWithCallback(400, 400, callback);
        GenericWindow window = GenericWindow.horizontalLayout("Draw something!", drawPanel);
        window.exitOnClose();
        window.setVisible(true);
    }
}
