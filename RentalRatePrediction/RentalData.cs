using Microsoft.ML.Data;

namespace RentalRatePrediction;

public class RentalData
{
    [LoadColumn(0)]
    public float SquareFootage { get; set; }
    [LoadColumn(1)]
    public float Bedrooms { get; set; }
    [LoadColumn(2)]
    public float Bathrooms { get; set; }
    [LoadColumn(3)]
    public string Location { get; set; }
    [LoadColumn(4)]
    [ColumnName("Label")]
    public float MonthlyRent { get; set; }
}