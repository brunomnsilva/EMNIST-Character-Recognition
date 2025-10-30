package com.brunomnsilva.unn_emnist.utils;

/**
 * A utility class that provides methods for displaying data in the console.
 *
 * @author brunomnsilva
 */
public class ConsoleUtilities {

/**
 * Prints a simple bar chart representation of softmax probabilities to the console.
 * <p>
 * Each label is displayed alongside a bar made of "█" characters,
 * with the length proportional to its corresponding softmax value.
 * </p>
 *
 * @param softmax an array of softmax probabilities (values between 0 and 1)
 * @param labels  an array of labels corresponding to each probability
 * @throws IllegalArgumentException if {@code softmax} and {@code labels} have different lengths
 */
public static void printSoftmaxBars(double[] softmax, String[] labels) {
        if (softmax.length != labels.length) {
            throw new IllegalArgumentException("Softmax and labels must have the same length");
        }

        int barMaxLength = 50; // Maximum bar length in characters

        System.out.println("📊 Softmax Probabilities:");
        for (int i = 0; i < softmax.length; i++) {
            int barLength = (int) (softmax[i] * barMaxLength);
            StringBuilder bar = new StringBuilder();
            for (int j = 0; j < barLength; j++) {
                bar.append("█");
            }

            System.out.printf("%-10s | %-50s | %.2f%%%n", labels[i], bar, softmax[i] * 100);
        }
        System.out.println();
    }

}
