package com.brunomnsilva.unn_emnist.utils;

import com.brunomnsilva.neuralnetworks.core.VectorN;
import com.brunomnsilva.neuralnetworks.dataset.Dataset;
import com.brunomnsilva.neuralnetworks.dataset.DatasetItem;
import com.brunomnsilva.neuralnetworks.models.mlp.Backpropagation;
import com.brunomnsilva.neuralnetworks.models.mlp.MLPNetwork;
import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.neuralnetworks.view.chart.Plot2D;

/**
 * Utility class providing helper methods for evaluating and visualizing
 * the performance of a Multi-Layer Perceptron (MLP) neural network.
 * <p>
 * This class includes methods for testing a trained network against
 * a dataset and for displaying the training error progression over time.
 * </p>
 *
 * @author brunomnsilva
 */
public class MLPUtilities {

    /**
     * Tests a trained MLP network against a given test dataset and returns
     * the classification accuracy as a percentage.
     * <p>
     * For each {@link DatasetItem} in the dataset, the method performs a
     * forward pass through the network using {@code recall()}, compares the
     * predicted output (via {@code argmax}) with the target output, and counts
     * the number of correct predictions.
     * </p>
     * <p>
     * Any incorrect predictions are printed to the console along with the
     * target output and the network's raw output vector.
     * </p>
     *
     * @param network      the trained {@link MLPNetwork} instance to be tested
     * @param testDataset  the {@link Dataset} containing input–output pairs
     *                     for testing the network
     * @return the classification accuracy (in percentage) of the network
     *         on the provided test dataset
     */
    public static double testNetwork(MLPNetwork network, Dataset testDataset) {

        int accurate = 0;
        for (DatasetItem item : testDataset) {

            VectorN networkOut = network.recall( item.getInput() );
            VectorN target = item.getTargetOutput();

            // Test recall accuracy with argmax
            VectorN argmax = VectorN.argmax(networkOut);
            if( target.compareTo(argmax) == 0) {
                accurate++;
            } else {
                System.out.printf("[FAILED] Target vs. Network Output (argmax | original) : %s vs. (%s | %s) \n", target, argmax, networkOut);
            }
        }
        // Compute dataset accuracy (%)
        return (accurate/(double)testDataset.size()) * 100;
    }

    /**
     * Displays a 2D plot showing the evolution of the training error (loss)
     * over time for a given {@link Backpropagation} training process.
     * <p>
     * This method creates a line plot of the loss function value versus
     * training epochs using {@link Plot2D}, and opens a graphical window
     * to visualize it.
     * </p>
     *
     * @param bp the {@link Backpropagation} object containing recorded
     *           loss function errors during training
     */
    public static void viewTrainError(Backpropagation bp) {

        Plot2D plot = new Plot2D.Builder().title("Training error")
                .linePlotFromTimeSeries(bp.getLossFunctionError())
                .xLabel("Epoch")
                .yLabel("Loss")
                .build();

        GenericWindow t = GenericWindow.horizontalLayout("Error Over Time", plot);
        t.setVisible(true);
    }

}
