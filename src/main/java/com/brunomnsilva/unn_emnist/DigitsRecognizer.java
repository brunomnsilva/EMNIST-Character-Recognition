package com.brunomnsilva.unn_emnist;

import com.brunomnsilva.neuralnetworks.core.VectorN;
import com.brunomnsilva.neuralnetworks.dataset.InvalidDatasetFormatException;
import com.brunomnsilva.neuralnetworks.models.mlp.MLPNetwork;
import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.unn_emnist.dataset.EMNISTConverter;
import com.brunomnsilva.unn_emnist.ui.HandwritingDrawPanel;
import com.brunomnsilva.unn_emnist.utils.ConsoleUtilities;

import java.io.IOException;
import java.util.function.Consumer;

/**
 * Simple demo for recognizing hand-drawn digits using a trained MLP model.
 * <p>
 * Loads a saved network, opens a drawing panel for user input,
 * classifies drawn digits in real time, and optionally evaluates
 * the model on a test dataset.
 * </p>
 *
 * @author brunomnsilva
 */
public class DigitsRecognizer {
    public static void main(String[] args) throws InvalidDatasetFormatException, IOException {

        // === Load a stored model
        MLPNetwork network = MLPNetwork.loadJSON("models/digits_mlp_model.json");
        if(network == null) {
            System.err.println("Model not found.");
            System.exit(1);
        }

        // === Test network with user-drawn digits
        Consumer<double[]> callback = data -> {
            // Get network response (softmax array) for image
            VectorN output = network.recall(VectorN.fromArray(data));

            int number = EMNISTConverter.onehot2digit.apply( output.values() ).intValue(); // {0, 2, ..., 9}

            ConsoleUtilities.printSoftmaxBars(output.values(), getNumberLabels());
            System.out.printf("🎯 The neural network model says the digit is a '%d'\n", number);
        };


        HandwritingDrawPanel drawPanel = new HandwritingDrawPanel(400, 400, callback);
        GenericWindow window = GenericWindow.horizontalLayout("Draw a digit!", drawPanel);
        window.exitOnClose();
        window.setVisible(true);

        //== Optional (test the loaded model against the test dataset, if files are present).
        /*
        Dataset testSet = new Dataset("dataset/digits/emnist-digits-test.data");
        DatasetNormalization normalization = new MinMaxNormalization(testSet);
        normalization.normalize(testSet);
        // Test the network
        System.out.println("Testing network with test dataset ...");
        double accuracy = MLPUtilities.testNetwork(network, testSet);
        System.out.println(String.format("-- Network Accuracy: %.2f %%", accuracy) );
        */
    }

    /** Returns an array of string labels "0"–"9" for display. */
    private static String[] getNumberLabels() {
        // Create {"1", "2", ..., "9"}
        String[] labels = new String[10];
        for(int i=0; i < 10; i++) {
            char letter = (char)(48 + i);
            labels[i] = Character.toString(letter);
        }
        return labels;
    }
}
