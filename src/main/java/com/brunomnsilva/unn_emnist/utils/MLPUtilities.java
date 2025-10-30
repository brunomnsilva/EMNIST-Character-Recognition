package com.brunomnsilva.unn_emnist.utils;

import com.brunomnsilva.neuralnetworks.core.VectorN;
import com.brunomnsilva.neuralnetworks.dataset.Dataset;
import com.brunomnsilva.neuralnetworks.dataset.DatasetItem;
import com.brunomnsilva.neuralnetworks.models.mlp.Backpropagation;
import com.brunomnsilva.neuralnetworks.models.mlp.MLPNetwork;
import com.brunomnsilva.neuralnetworks.view.GenericWindow;
import com.brunomnsilva.neuralnetworks.view.chart.Plot2D;

public class MLPUtilities {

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
