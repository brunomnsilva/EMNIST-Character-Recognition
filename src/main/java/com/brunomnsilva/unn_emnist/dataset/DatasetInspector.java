package com.brunomnsilva.unn_emnist.dataset;

import com.brunomnsilva.unn_emnist.ui.GrayscaleImagePanel;
import java.io.IOException;
import java.util.Scanner;

import com.brunomnsilva.neuralnetworks.dataset.*;

import javax.swing.*;

/**
 * Program that opens a EMINST (converted) dataset and allows to visualize the character images.
 *
 * @author brunomnsilva
 */
public class DatasetInspector {

    private final static String[] DATASET_NAMES = {
            "EMNIST Digits Train Dataset",
            "EMNIST Digits Test Dataset",
            "EMNIST Letters Train Dataset",
            "EMNIST Letters Test Dataset",
    };

    private final static String[] DATASET_FILES = {
            "datasets/digits/emnist-digits-train.data",
            "datasets/digits/emnist-digits-test.data",
            "datasets/letters/emnist-letters-train.data",
            "datasets/letters/emnist-letters-test.data"
    };

    public static void main(String[] args) throws IOException, InvalidDatasetFormatException {

        System.out.println("=== 🔎 EMINST DATASETS INSPECTOR ===");
        Scanner sc = new Scanner(System.in);

        String filename;

        do {
            filename = menuDataset(sc);
            if (filename == null) break; // exit

            Dataset dataset = new Dataset(filename);

            int datasetSize = dataset.size();
            DatasetNormalization normalization = new MinMaxNormalization(dataset);
            normalization.normalize(dataset);

            System.out.printf("ℹ️ There are %d items in the dataset. \n", datasetSize);

            int index;
            while(true) {
                index = readInteger(sc, "Item index (-1 to return)?", -1, datasetSize - 1);

                if(index < 0) break;

                double[] entry = dataset.get(index).getInput().values();

                SwingUtilities.invokeLater(() -> {
                    GrayscaleImagePanel imagePanel = new GrayscaleImagePanel(entry , 28, 28);
                    JFrame frame = new JFrame("MNIST Image");
                    frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
                    frame.add(imagePanel);
                    frame.pack();
                    frame.setLocationRelativeTo(null);
                    frame.setVisible(true);
                });
            }

        } while(true);
        System.out.println("Bye! 👋 Make sure to close all windows to terminate program.");
    }

    private static String menuDataset(Scanner sc) {
        for(int i=0; i < DATASET_NAMES.length; i++) {
            System.out.printf("%d. %s\n", (i+1), DATASET_NAMES[i]);
        }
        System.out.printf("%d. Quit Program\n", DATASET_NAMES.length + 1);

        int option = readInteger(sc, "Option?", 1, DATASET_NAMES.length + 1);
        return option != DATASET_NAMES.length + 1 ? DATASET_FILES[option] : null;
    }

    private static int readInteger(Scanner sc, String prompt, int minValue, int maxValue) {
        while (true) {
            try {
                System.out.print(prompt + ": ");
                String line = sc.nextLine();
                int value = Integer.parseInt(line);

                if(value < minValue || value > maxValue) {
                    System.out.printf("\t❌ Invalid value. Expected numbers are in [%d, %d]\n", minValue, maxValue);
                    continue;
                }

                return value;
            } catch(Exception e) {
                System.out.println("\t❌ Invalid input, expecting a number. Try again.");
            }
        }
    }
}
