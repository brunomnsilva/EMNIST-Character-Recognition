package com.brunomnsilva.unn_emnist;

import com.brunomnsilva.neuralnetworks.dataset.*;
import com.brunomnsilva.neuralnetworks.models.mlp.Backpropagation;
import com.brunomnsilva.neuralnetworks.models.mlp.MLPNetwork;
import com.brunomnsilva.neuralnetworks.models.mlp.activation.ReLUActivation;
import com.brunomnsilva.neuralnetworks.models.mlp.activation.SoftmaxActivation;
import com.brunomnsilva.neuralnetworks.models.mlp.init.HeInitializer;
import com.brunomnsilva.neuralnetworks.models.mlp.loss.CrossEntropyLoss;
import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.neuralnetworks.view.mlp.MLPNetworkVisualizationPanel;
import com.brunomnsilva.unn_emnist.utils.MLPUtilities;

import java.io.IOException;

/**
 * Simple training program for creating and testing an MLP model
 * on the EMNIST Letters dataset.
 * <p>
 * Loads the dataset, normalizes it, builds a small neural network,
 * trains it using backpropagation, shows training progress, evaluates the final accuracy
 * and stores the model.
 * </p>
 *
 * @author brunomnsilva
 */
public class LettersModelCreate {
    public static void main(String[] args) throws InvalidDatasetFormatException, IOException {

        // === Load dataset
        Dataset trainSet = new Dataset("datasets/letters/emnist-letters-train.data");
        Dataset testSet = new Dataset("datasets/letters/emnist-letters-test.data");

        // === Normalize dataset
        DatasetNormalization normalization = new MinMaxNormalization(trainSet);
        normalization.normalize(trainSet);
        normalization.normalize(testSet);

        trainSet.shuffle();

        // Create network architecture -- it is problem dependent and results may vary
        // due to the random initialization of weights and dataset split
        MLPNetwork network = new MLPNetwork.Builder()
                .addInputLayer(trainSet.inputDimensionality())
                .addHiddenLayer(48, ReLUActivation.class, 0.1)
                //.addHiddenLayer(18, ReLUActivation.class, 0)
                .addHiddenLayer(32, ReLUActivation.class, 0.1)
                .addOutputLayer(trainSet.outputDimensionality(), SoftmaxActivation.class, 0) // Our target outputs are in [0,1]
                //.withWeightInitializer(new UniformInitializer(-0.3, 0.3))
                .withWeightInitializer(new HeInitializer())
                .build();

        System.out.println( network );

        // Visualize the network, even during training
        MLPNetworkVisualizationPanel networkViz = new MLPNetworkVisualizationPanel(network);
        GenericWindow window = GenericWindow.horizontalLayout("MLP Network", networkViz);
        window.exitOnClose();
        window.setVisible(true);

        // Train the model
        Backpropagation backpropagation = new Backpropagation.Builder(trainSet, network)
                .withLearningRate(0.001)
                .withBiasUpdate(true)
                .forNumberEpochs(20)
                .untilMinimumError(0.01)
                .withLossFunction(CrossEntropyLoss.class)
                .build();
        //backpropagation.addObserver(networkViz);

        System.out.println("Training network with train dataset... ");
        backpropagation.trainNetwork();

        // Visualize convergence of training procedure
        MLPUtilities.viewTrainError(backpropagation);

        // Test the network
        System.out.println("Testing network with test dataset ...");
        double accuracy = MLPUtilities.testNetwork(network, testSet);
        System.out.println(String.format("-- Network Accuracy: %.2f %%", accuracy) );

        MLPNetwork.saveJSON(network, "models/letters_mlp_model.json");
    }
}
