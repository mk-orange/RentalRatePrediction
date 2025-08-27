using Microsoft.ML.Data;

namespace RentalRatePrediction;

public class RentalPrediction
{
    [ColumnName("Score")]
    public float PredictedRent { get; set; }
}