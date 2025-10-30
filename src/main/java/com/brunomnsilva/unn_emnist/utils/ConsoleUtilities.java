package com.brunomnsilva.unn_emnist.utils;

public class ConsoleUtilities {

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
