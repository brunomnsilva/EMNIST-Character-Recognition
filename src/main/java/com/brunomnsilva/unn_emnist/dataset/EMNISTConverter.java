package com.brunomnsilva.unn_emnist.dataset;

import com.brunomnsilva.neuralnetworks.core.CSVUtils;
import com.brunomnsilva.neuralnetworks.dataset.YamlDatasetHeader;
import com.opencsv.CSVReader;
import com.opencsv.CSVReaderBuilder;

import java.io.BufferedReader;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.text.DecimalFormat;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;
import java.util.stream.IntStream;

/**
 * Performs conversion of EMNIST format datasets to Ubiquitous Neural Networks library format.
 * <p>
 * Original datasets at: https://www.kaggle.com/datasets/crawford/emnist
 * </p>
 *
 * @author brunomnsilva
 */
public class EMNISTConverter {

    /*
    The helper functions map the original classes of the EMNIST dataset to other representations.
    See, e.g., emnist-letters-mapping.txt in the original dataset.
    */
    public static Function<Double, double[]> letter2onehot = letter -> {
        double[] mapping = new double[26];
        mapping[letter.intValue() - 1] = 1;
        return mapping;
    };

    public static Function<double[], Double> onehot2letter = onehotvec -> {
        int index = IntStream.range(0, onehotvec.length)
                .reduce((i, j) -> onehotvec[i] >= onehotvec[j] ? i : j)
                .orElse(-1);

        return Double.valueOf(index + 1);
    };

    public static Function<Double, double[]> digit2onehot = number -> {
        double[] mapping = new double[10];
        mapping[number.intValue()] = 1;
        return mapping;
    };

    public static Function<double[], Double> onehot2digit = onehotvec -> {
        int index = IntStream.range(0, onehotvec.length)
                .reduce((i, j) -> onehotvec[i] >= onehotvec[j] ? i : j)
                .orElse(-1);

        return Double.valueOf(index);
    };

    private static void convertDataset(String inputFilePath, String outputFilePath,
                                       String datasetName,
                                       int inputs, int outputs,
                                       Function<Double, double[]> mapper) throws IOException {

        // Create dataset with YAML header
        Locale.setDefault(Locale.US); //'.' as decimal separator

        String descriptionHeader = "Converted from original at https://www.kaggle.com/datasets/crawford/emnist";

        List<String> variables = new ArrayList<>();

        // Inputs (individual pixel values of a 28x28 image)
        for(int i = 0; i < inputs; i++) {
            variables.add("px_" + i);
        }

        // Outputs (classes: digits or letters)
        for(int i = 0; i < outputs; i++) {
            variables.add("Class_" + i);
        }

        YamlDatasetHeader header = new YamlDatasetHeader(datasetName, descriptionHeader, variables, inputs, outputs);

        FileWriter fw = new FileWriter(outputFilePath);

        fw.write(header.exportContents());

        // Parse original EMNIST csv file and add each entry to the dataset with output mapping (one-hot encoding)

        Path filePath = Paths.get(inputFilePath);
        BufferedReader reader = Files.newBufferedReader(filePath);

        // Since all values are integers, we'll format them without decimal places.
        // This will keep the converted files in similar size to the originals
        DecimalFormat df = new DecimalFormat("#.##"); // pattern without trailing .0

        CSVReader csvReader = new CSVReaderBuilder(reader).build();

        for (String[] entry : csvReader) {
            double number = Double.parseDouble(entry[0]);

            double[] numberOutputArray = mapper.apply(number);
            double[] image = new double[entry.length - 1];

            for (int i = 1; i < entry.length; i++) {
                image[i - 1] = Double.parseDouble(entry[i]);
            }

            double[] merged = new double[image.length + numberOutputArray.length];

            System.arraycopy(image, 0, merged, 0, image.length);
            System.arraycopy(numberOutputArray, 0, merged, image.length, numberOutputArray.length);

            // Append entry to converted file, keeping values formatted without decimal places
            CSVUtils.appendValuesToFile(fw, df, merged);
        }

        fw.close();
    }

    public static void main(String[] args) throws IOException {
        /*
        The letter datasets represent A = 1, B = 2, ... Z = 26
        The digit dataset represent 0 = 0, 1 = 1, ... 9 = 9.

        The mapper functions perform one-hot encodings, e.g.:
            digit 0 -> [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            digit 1 -> [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        */

        System.out.println("ℹ️ Converting EMNIST Digits Dataset (Train)... ");
        convertDataset("datasets/digits/emnist-digits-train.csv",
                "datasets/digits/emnist-digits-train.data",
                "EMNIST Digits Dataset (Train)",
                784,
                10,
                digit2onehot);

        System.out.println("ℹ️ Converting EMNIST Digits Dataset (Test)... ");
        convertDataset("datasets/digits/emnist-digits-test.csv",
                "datasets/digits/emnist-digits-test.data",
                "EMNIST Digits Dataset (Test)",
                784,
                10,
                digit2onehot);

        System.out.println("ℹ️ Converting EMNIST Letters Dataset (Train)... ");
        convertDataset("datasets/letters/emnist-letters-train.csv",
                "datasets/letters/emnist-letters-train.data",
                "EMNIST Letters Dataset (Train)",
                784,
                26,
                letter2onehot);

        System.out.println("ℹ️ Converting EMNIST Letters Dataset (Test)... ");
        convertDataset("datasets/letters/emnist-letters-test.csv",
                "datasets/letters/emnist-letters-test.data",
                "EMNIST Letters Dataset (Test)",
                784,
                26,
                letter2onehot);

        System.out.println("Done.");
    }
}
