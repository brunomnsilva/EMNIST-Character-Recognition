package com.brunomnsilva.unn_emnist;

import com.brunomnsilva.neuralnetworks.core.VectorN;
import com.brunomnsilva.neuralnetworks.dataset.Dataset;
import com.brunomnsilva.neuralnetworks.dataset.DatasetNormalization;
import com.brunomnsilva.neuralnetworks.dataset.InvalidDatasetFormatException;
import com.brunomnsilva.neuralnetworks.dataset.MinMaxNormalization;
import com.brunomnsilva.neuralnetworks.models.mlp.MLPNetwork;
import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.unn_emnist.dataset.EMNISTConverter;
import com.brunomnsilva.unn_emnist.ui.FreeDrawPanelWithCallback;
import com.brunomnsilva.unn_emnist.utils.ConsoleUtilities;
import com.brunomnsilva.unn_emnist.utils.MLPUtilities;

import java.io.IOException;
import java.util.function.Consumer;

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

            System.out.printf("🎯 The neural network model says the digit is a '%d'\n", number);
            ConsoleUtilities.printSoftmaxBars(output.values(), getNumberLabels());
        };


        FreeDrawPanelWithCallback drawPanel = new FreeDrawPanelWithCallback(400, 400, callback);
        GenericWindow window = GenericWindow.horizontalLayout("Draw a digit!", drawPanel);
        window.exitOnClose();
        window.setVisible(true);

        //==
        Dataset testSet = new Dataset("dataset/digits/emnist-digits-test.data");
        DatasetNormalization normalization = new MinMaxNormalization(testSet);
        normalization.normalize(testSet);
        // Test the network
        System.out.println("Testing network with test dataset ...");
        double accuracy = MLPUtilities.testNetwork(network, testSet);
        System.out.println(String.format("-- Network Accuracy: %.2f %%", accuracy) );
    }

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
