using Microsoft.ML;
using Microsoft.ML.Trainers.FastTree;

namespace RentalRatePrediction;

// Step 1: Define the data schema classes
// RentalData and RentalPrediction are defined in separate files.

class Program
{
    private static readonly string DataPath = Path.Combine(Environment.CurrentDirectory, "Data", "rental_history.csv");
    private static readonly string ModelPath = Path.Combine(Environment.CurrentDirectory, "Model.zip");

    static void Main(string[] args)
    {
        var mlContext = new MLContext(seed: 0);

        // Step 2: Load the data
        IDataView dataView = mlContext.Data.LoadFromTextFile<RentalData>(DataPath, hasHeader: true, separatorChar: ',');

        // Step 3: Split data into training and testing sets
        var splitDataView = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
        var trainSet = splitDataView.TrainSet;
        var testSet = splitDataView.TestSet;

        // Step 4: Define the machine learning pipeline
        var pipeline = mlContext.Transforms.Categorical.OneHotEncoding("Location")
            .Append(mlContext.Transforms.Concatenate("Features", "SquareFootage", "Bedrooms", "Bathrooms", "Location"))
            .Append(mlContext.Regression.Trainers.FastTree(new FastTreeRegressionTrainer.Options
            {
                NumberOfLeaves = 20, // Adjust parameters for better performance
                NumberOfTrees = 50,
                MinimumExampleCountPerLeaf = 1
            }));

        Console.WriteLine("Starting model training...");

        // Step 5: Train the model
        var model = pipeline.Fit(trainSet);

        Console.WriteLine("Model training finished.");

        // Step 6: Evaluate the model
        Evaluate(mlContext, model, testSet);

        // Step 7: Save the model for future use
        mlContext.Model.Save(model, dataView.Schema, ModelPath);
        Console.WriteLine($"Model saved to {ModelPath}");

        // Step 8: Use the trained model to make a prediction
        TestSinglePrediction(mlContext, model);
    }

    private static void Evaluate(MLContext mlContext, ITransformer model, IDataView testSet)
    {
        Console.WriteLine("Evaluating model performance...");
        var predictions = model.Transform(testSet);
        var metrics = mlContext.Regression.Evaluate(predictions, "Label");

        Console.WriteLine($"* Evaluation Metrics *");
        Console.WriteLine($"R-Squared: {metrics.RSquared:P2} (The closer to 100%, the better)");
        Console.WriteLine($"Root Mean Squared Error (RMSE): {metrics.RootMeanSquaredError:C} (Average error, in currency)");
    }

    private static void TestSinglePrediction(MLContext mlContext, ITransformer model)
    {
        Console.WriteLine("\nTesting a single prediction...");

        // Create a prediction engine
        var predictionEngine = mlContext.Model.CreatePredictionEngine<RentalData, RentalPrediction>(model);

        // Sample data for a new property
        var newProperty = new RentalData
        {
            SquareFootage = 1500,
            Bedrooms = 3,
            Bathrooms = 2,
            Location = "Suburban"
        };

        // Make the prediction
        var prediction = predictionEngine.Predict(newProperty);

        Console.WriteLine($"* Prediction Result *");
        Console.WriteLine($"Property: SqFt={newProperty.SquareFootage}, Beds={newProperty.Bedrooms}, Baths={newProperty.Bathrooms}, Location={newProperty.Location}");
        Console.WriteLine($"Predicted rent: {prediction.PredictedRent:C}");
    }
}