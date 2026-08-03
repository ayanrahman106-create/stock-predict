/**
 * StockDSA.java
 * -------------
 * Educational Java/DSA Component for the
 * "Stock Prediction Using Machine Learning" NTCC Project
 *
 * B.Tech CSE, 3rd Year
 *
 * This standalone Java program demonstrates core Data Structures and
 * Algorithms concepts applied to stock price data:
 *
 *   1. Array-based storage of stock prices
 *   2. Linear Search
 *   3. Binary Search (on sorted data)
 *   4. Bubble Sort
 *   5. Selection Sort
 *   6. Finding Maximum and Minimum price
 *   7. Calculating Simple Moving Average
 *   8. HashMap for stock symbol lookup
 *
 * NOTE: This is an educational standalone program.
 *       The actual ML prediction is implemented in Python (scikit-learn).
 *       This component is NOT connected to the Python ML pipeline.
 *
 * How to compile and run:
 *   javac StockDSA.java
 *   java StockDSA
 */

import java.util.HashMap;
import java.util.Map;

public class StockDSA {

    // ─────────────────────────────────────────────────────────
    // 1. Array Storage
    // ─────────────────────────────────────────────────────────

    /**
     * Represents one day's stock data.
     * In a real application, this could be stored in a database
     * or a CSV file read by pandas.
     */
    static class StockEntry {
        String date;
        double open;
        double high;
        double low;
        double close;
        long   volume;

        StockEntry(String date, double open, double high, double low, double close, long volume) {
            this.date   = date;
            this.open   = open;
            this.high   = high;
            this.low    = low;
            this.close  = close;
            this.volume = volume;
        }

        @Override
        public String toString() {
            return String.format("%-12s | Open: %8.2f | High: %8.2f | Low: %8.2f | Close: %8.2f | Volume: %,d",
                date, open, high, low, close, volume);
        }
    }

    // ─────────────────────────────────────────────────────────
    // 2. Linear Search
    // ─────────────────────────────────────────────────────────

    /**
     * Linear Search: scan every element until target is found.
     * Time Complexity: O(n)
     *
     * @param prices array of closing prices
     * @param target price to search for
     * @return index of target if found, else -1
     */
    static int linearSearch(double[] prices, double target) {
        for (int i = 0; i < prices.length; i++) {
            if (Math.abs(prices[i] - target) < 0.001) { // floating-point tolerance
                return i;
            }
        }
        return -1;
    }

    // ─────────────────────────────────────────────────────────
    // 3. Binary Search
    // ─────────────────────────────────────────────────────────

    /**
     * Binary Search: requires SORTED array. Halves the search space.
     * Time Complexity: O(log n)
     *
     * @param sortedPrices sorted array of closing prices
     * @param target       price to search for
     * @return index if found, else -1
     */
    static int binarySearch(double[] sortedPrices, double target) {
        int left = 0, right = sortedPrices.length - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (Math.abs(sortedPrices[mid] - target) < 0.001) {
                return mid;
            } else if (sortedPrices[mid] < target) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        return -1;
    }

    // ─────────────────────────────────────────────────────────
    // 4. Bubble Sort
    // ─────────────────────────────────────────────────────────

    /**
     * Bubble Sort: repeatedly swap adjacent elements if out of order.
     * Time Complexity: O(n²) — simple but slow for large datasets.
     *
     * @param arr array to sort (modified in-place)
     */
    static void bubbleSort(double[] arr) {
        int n = arr.length;
        boolean swapped;
        for (int i = 0; i < n - 1; i++) {
            swapped = false;
            for (int j = 0; j < n - i - 1; j++) {
                if (arr[j] > arr[j + 1]) {
                    // Swap
                    double temp = arr[j];
                    arr[j]      = arr[j + 1];
                    arr[j + 1]  = temp;
                    swapped     = true;
                }
            }
            if (!swapped) break; // Already sorted — optimisation
        }
    }

    // ─────────────────────────────────────────────────────────
    // 5. Selection Sort
    // ─────────────────────────────────────────────────────────

    /**
     * Selection Sort: find the minimum element and place it at the start.
     * Time Complexity: O(n²)
     *
     * @param arr array to sort (modified in-place)
     */
    static void selectionSort(double[] arr) {
        int n = arr.length;
        for (int i = 0; i < n - 1; i++) {
            int minIdx = i;
            for (int j = i + 1; j < n; j++) {
                if (arr[j] < arr[minIdx]) {
                    minIdx = j;
                }
            }
            // Swap arr[i] and arr[minIdx]
            double temp  = arr[minIdx];
            arr[minIdx]  = arr[i];
            arr[i]       = temp;
        }
    }

    // ─────────────────────────────────────────────────────────
    // 6. Max & Min price
    // ─────────────────────────────────────────────────────────

    /**
     * Find the maximum closing price in the array.
     * Time Complexity: O(n)
     */
    static double findMax(double[] prices) {
        double max = prices[0];
        for (double p : prices) if (p > max) max = p;
        return max;
    }

    /**
     * Find the minimum closing price in the array.
     * Time Complexity: O(n)
     */
    static double findMin(double[] prices) {
        double min = prices[0];
        for (double p : prices) if (p < min) min = p;
        return min;
    }

    // ─────────────────────────────────────────────────────────
    // 7. Simple Moving Average
    // ─────────────────────────────────────────────────────────

    /**
     * Calculate Simple Moving Average (SMA) for a given window.
     *
     * SMA is used in stock technical analysis to smooth price data
     * and identify trends.
     *
     * @param prices array of closing prices
     * @param window number of days to average
     * @return array of SMA values (first window-1 values are 0.0)
     */
    static double[] simpleMovingAverage(double[] prices, int window) {
        double[] sma = new double[prices.length];
        for (int i = window - 1; i < prices.length; i++) {
            double sum = 0;
            for (int j = i - window + 1; j <= i; j++) {
                sum += prices[j];
            }
            sma[i] = sum / window;
        }
        return sma;
    }

    /**
     * Calculate simple average of all prices.
     */
    static double average(double[] prices) {
        double sum = 0;
        for (double p : prices) sum += p;
        return sum / prices.length;
    }

    // ─────────────────────────────────────────────────────────
    // 8. HashMap: Stock Symbol → Company Name
    // ─────────────────────────────────────────────────────────

    /**
     * Demonstrate HashMap for O(1) stock symbol lookup.
     * In a real application, this could map ticker symbols to metadata.
     */
    static Map<String, String> buildStockDirectory() {
        Map<String, String> directory = new HashMap<>();
        directory.put("RELIANCE",  "Reliance Industries Ltd");
        directory.put("TCS",       "Tata Consultancy Services");
        directory.put("INFY",      "Infosys Ltd");
        directory.put("HDFCBANK",  "HDFC Bank Ltd");
        directory.put("ICICIBANK", "ICICI Bank Ltd");
        directory.put("WIPRO",     "Wipro Ltd");
        directory.put("ONGC",      "Oil and Natural Gas Corporation");
        directory.put("TATAMOTORS","Tata Motors Ltd");
        directory.put("SBIN",      "State Bank of India");
        directory.put("BAJFINANCE","Bajaj Finance Ltd");
        return directory;
    }

    // ─────────────────────────────────────────────────────────
    // Helper: print a double array
    // ─────────────────────────────────────────────────────────

    static void printArray(double[] arr, int maxDisplay) {
        System.out.print("  [ ");
        int display = Math.min(arr.length, maxDisplay);
        for (int i = 0; i < display; i++) {
            System.out.printf("%.2f", arr[i]);
            if (i < display - 1) System.out.print(", ");
        }
        if (arr.length > maxDisplay) System.out.print(", ...");
        System.out.println(" ]");
    }

    // ─────────────────────────────────────────────────────────
    // MAIN — demonstrates all DSA operations
    // ─────────────────────────────────────────────────────────

    public static void main(String[] args) {

        System.out.println("╔══════════════════════════════════════════════════════════╗");
        System.out.println("║   Stock Prediction Using Machine Learning                ║");
        System.out.println("║   Java / DSA Educational Component                      ║");
        System.out.println("║   B.Tech CSE NTCC Project                               ║");
        System.out.println("╚══════════════════════════════════════════════════════════╝");
        System.out.println();

        // ── Sample Stock Dataset (Array Storage) ─────────────────────
        StockEntry[] stockData = {
            new StockEntry("2024-01-02", 2380.00, 2430.50, 2360.00, 2415.30, 4_500_000),
            new StockEntry("2024-01-03", 2415.00, 2460.00, 2400.00, 2440.75, 5_200_000),
            new StockEntry("2024-01-04", 2440.00, 2480.00, 2425.00, 2398.20, 3_800_000),
            new StockEntry("2024-01-05", 2398.00, 2420.00, 2370.00, 2410.60, 6_100_000),
            new StockEntry("2024-01-08", 2410.00, 2455.00, 2390.00, 2450.90, 4_700_000),
            new StockEntry("2024-01-09", 2450.00, 2500.00, 2435.00, 2488.15, 5_900_000),
            new StockEntry("2024-01-10", 2488.00, 2510.00, 2460.00, 2475.30, 4_200_000),
            new StockEntry("2024-01-11", 2475.00, 2490.00, 2440.00, 2462.80, 3_600_000),
            new StockEntry("2024-01-12", 2462.00, 2520.00, 2455.00, 2515.40, 7_300_000),
            new StockEntry("2024-01-15", 2515.00, 2560.00, 2500.00, 2545.60, 6_800_000),
        };

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("1. ARRAY STORAGE — Stock Data");
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("   DSA Concept: Array stores N stock records sequentially.");
        System.out.println("   Access by index: O(1)");
        System.out.println();
        System.out.println("   Date         | Open     | High     | Low      | Close    | Volume");
        System.out.println("   " + "-".repeat(80));
        for (StockEntry e : stockData) {
            System.out.println("   " + e);
        }
        System.out.println();

        // Extract closing prices into a double array
        double[] closingPrices = new double[stockData.length];
        for (int i = 0; i < stockData.length; i++) {
            closingPrices[i] = stockData[i].close;
        }

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("2. MAX & MIN PRICE");
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.printf("   Maximum Closing Price : ₹ %.2f%n", findMax(closingPrices));
        System.out.printf("   Minimum Closing Price : ₹ %.2f%n", findMin(closingPrices));
        System.out.printf("   Average Closing Price : ₹ %.2f%n", average(closingPrices));
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("3. LINEAR SEARCH — O(n)");
        System.out.println("══════════════════════════════════════════════════════════");
        double searchTarget = 2488.15;
        System.out.printf("   Searching for closing price: ₹ %.2f%n", searchTarget);
        int found = linearSearch(closingPrices, searchTarget);
        if (found != -1)
            System.out.printf("   Found at index %d  (Date: %s)%n", found, stockData[found].date);
        else
            System.out.println("   Not found.");
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("4. BUBBLE SORT — O(n²)");
        System.out.println("══════════════════════════════════════════════════════════");
        double[] bubbleSorted = closingPrices.clone();
        System.out.print("   Before sort: ");
        printArray(bubbleSorted, 10);
        bubbleSort(bubbleSorted);
        System.out.print("   After sort : ");
        printArray(bubbleSorted, 10);
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("5. SELECTION SORT — O(n²)");
        System.out.println("══════════════════════════════════════════════════════════");
        double[] selSorted = closingPrices.clone();
        System.out.print("   Before sort: ");
        printArray(selSorted, 10);
        selectionSort(selSorted);
        System.out.print("   After sort : ");
        printArray(selSorted, 10);
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("6. BINARY SEARCH (on sorted array) — O(log n)");
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.printf("   Searching for closing price: ₹ %.2f in sorted array%n", searchTarget);
        int bsFound = binarySearch(bubbleSorted, searchTarget);
        if (bsFound != -1)
            System.out.printf("   Found at sorted index %d%n", bsFound);
        else
            System.out.println("   Not found.");
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("7. SIMPLE MOVING AVERAGE (5-day window)");
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("   SMA smooths price data to reveal underlying trend.");
        System.out.println("   Used as a feature in the ML model (ma_5, ma_10).");
        double[] sma5 = simpleMovingAverage(closingPrices, 5);
        System.out.println("   Date         | Close Price | 5-Day SMA");
        System.out.println("   " + "-".repeat(46));
        for (int i = 0; i < closingPrices.length; i++) {
            String smaStr = (i < 4) ? "   N/A  " : String.format("%8.2f", sma5[i]);
            System.out.printf("   %-12s | %11.2f | %s%n",
                stockData[i].date, closingPrices[i], smaStr);
        }
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("8. HASHMAP — Stock Symbol Lookup — O(1) average");
        System.out.println("══════════════════════════════════════════════════════════");
        Map<String, String> directory = buildStockDirectory();
        String[] lookups = { "RELIANCE", "TCS", "INFY", "INVALID_TICKER" };
        System.out.println("   Symbol       | Company Name");
        System.out.println("   " + "-".repeat(50));
        for (String symbol : lookups) {
            String company = directory.getOrDefault(symbol, "NOT FOUND");
            System.out.printf("   %-12s | %s%n", symbol, company);
        }
        System.out.println();

        // ─────────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("SUMMARY OF DSA CONCEPTS DEMONSTRATED");
        System.out.println("══════════════════════════════════════════════════════════");
        System.out.println("   Concept              | Time Complexity | Use Case");
        System.out.println("   " + "-".repeat(60));
        System.out.println("   Array Storage        | O(1) access     | Store OHLCV data");
        System.out.println("   Max/Min              | O(n)            | Price range analysis");
        System.out.println("   Linear Search        | O(n)            | Find specific price");
        System.out.println("   Bubble Sort          | O(n²)           | Sort prices");
        System.out.println("   Selection Sort       | O(n²)           | Sort prices");
        System.out.println("   Binary Search        | O(log n)        | Fast price lookup");
        System.out.println("   Simple Moving Avg    | O(n × window)   | Trend smoothing");
        System.out.println("   HashMap Lookup       | O(1) average    | Symbol → Company");
        System.out.println();
        System.out.println("╔══════════════════════════════════════════════════════════╗");
        System.out.println("║  The actual ML models (Linear Regression,               ║");
        System.out.println("║  Random Forest) are implemented in Python using         ║");
        System.out.println("║  scikit-learn. See app.py, model.py, preprocessing.py   ║");
        System.out.println("╚══════════════════════════════════════════════════════════╝");
    }
}
