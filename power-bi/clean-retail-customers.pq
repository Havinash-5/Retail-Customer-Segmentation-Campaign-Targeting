// Create a blank query named fxMarketing and paste this function in Advanced Editor.
// Pass the absolute path to the project's tab-delimited data/raw/retail-marketing.csv.
// The returned record has Cleaned, Audit, and Correlation tables.
(SourcePath as text) as record =>
let
    Source = Csv.Document(File.Contents(SourcePath), [Delimiter="#(tab)", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),
    TextColumns = {"Education", "Marital_Status", "Dt_Customer"},
    NumericColumns = List.Difference(Table.ColumnNames(Headers), TextColumns),
    NumericBlanks = Table.ReplaceValue(Headers, "", null, Replacer.ReplaceValue, NumericColumns),
    Numbers = Table.TransformColumnTypes(NumericBlanks, List.Transform(NumericColumns, each {_, type number}), "en-US"),
    Dates = Table.TransformColumns(Numbers, {{"Dt_Customer", each Date.FromText(_, [Format="dd-MM-yyyy", Culture="en-GB"]), type date}}),
    ReferenceDate = List.Max(Dates[Dt_Customer]),
    PlausibleAge = Table.SelectRows(Dates, each Date.Year(ReferenceDate)-[Year_Birth] >= 18 and Date.Year(ReferenceDate)-[Year_Birth] <= 100),
    Quantile = (values as list, probability as number) as number =>
        let Sorted=List.Sort(List.RemoveNulls(values)), Position=(List.Count(Sorted)-1)*probability,
            Lower=Number.RoundDown(Position), Upper=Number.RoundUp(Position)
        in Sorted{Lower}+(Position-Lower)*(Sorted{Upper}-Sorted{Lower}),
    Q1 = Quantile(PlausibleAge[Income], 0.25),
    Q3 = Quantile(PlausibleAge[Income], 0.75),
    IncomeUpperFence = Q3+3*(Q3-Q1),
    PlausibleIncome = Table.SelectRows(PlausibleAge, each [Income]=null or ([Income]>=0 and [Income]<=IncomeUpperFence)),
    MedianIncome = List.Median(List.RemoveNulls(PlausibleIncome[Income])),
    Flagged = Table.AddColumn(PlausibleIncome, "Income_Imputed", each if [Income]=null then 1 else 0, Int64.Type),
    Imputed = Table.ReplaceValue(Flagged, null, MedianIncome, Replacer.ReplaceValue, {"Income"}),
    Categories = Table.TransformColumns(Imputed, {{"Marital_Status", each if _="Alone" then "Single" else if List.Contains({"Absurd","YOLO"},_) then "Unknown" else _, type text}}),
    Age = Table.AddColumn(Categories, "Age", each Date.Year(ReferenceDate)-[Year_Birth], Int64.Type),
    Tenure = Table.AddColumn(Age, "Customer_Tenure_Days", each Duration.Days(ReferenceDate-[Dt_Customer]), Int64.Type),
    Spending = Table.AddColumn(Tenure, "TotalSpending", each [MntWines]+[MntFruits]+[MntMeatProducts]+[MntFishProducts]+[MntSweetProducts]+[MntGoldProds], Int64.Type),
    Purchases = Table.AddColumn(Spending, "TotalPurchases", each [NumWebPurchases]+[NumCatalogPurchases]+[NumStorePurchases], Int64.Type),
    Children = Table.AddColumn(Purchases, "TotalChildren", each [Kidhome]+[Teenhome], Int64.Type),
    Bands = Table.AddColumn(Children, "IncomeBand", each if [Income]<25000 then "Below 25k" else if [Income]<50000 then "25k-50k" else if [Income]<75000 then "50k-75k" else "75k+", type text),
    AgeBins = Table.AddColumn(Bands, "Age_Bin", each Number.RoundDown([Age]/10)*10, Int64.Type),
    Cleaned = Table.AddColumn(AgeBins, "Income_Bin", each Number.RoundDown([Income]/10000)*10000, Int64.Type),
    Audit = #table({"Step","Affected","Action"}, {
        {"Raw rows",Table.RowCount(Dates),"Read source"},
        {"Implausible age",Table.RowCount(Dates)-Table.RowCount(PlausibleAge),"Remove ages outside 18-100"},
        {"Extreme income",Table.RowCount(PlausibleAge)-Table.RowCount(PlausibleIncome),"Remove negative income or income above Q3+3*IQR"},
        {"Missing income",List.Sum(Flagged[Income_Imputed]),"Impute retained-row median and add flag"},
        {"Marital-status normalization",Table.RowCount(Table.SelectRows(Imputed, each List.Contains({"Alone","Absurd","YOLO"},[Marital_Status]))),"Alone -> Single; Absurd/YOLO -> Unknown"},
        {"Derived columns",Table.RowCount(Cleaned),"Age, tenure, spending, purchases, children, income band and bins"},
        {"Final rows",Table.RowCount(Cleaned),"Retain campaign and complaint columns"}
    }),
    CorrelationFeatures = {"Income","Age","Recency","TotalSpending","TotalPurchases","TotalChildren","Customer_Tenure_Days","NumWebVisitsMonth"},
    Pearson = (first as text, second as text) as number =>
        let X=Table.Column(Cleaned,first), Y=Table.Column(Cleaned,second),
            MX=List.Average(X), MY=List.Average(Y),
            DX=List.Transform(X,each _-MX), DY=List.Transform(Y,each _-MY),
            Numerator=List.Sum(List.Transform(List.Zip({DX,DY}),each _{0}*_{1})),
            Denominator=Number.Sqrt(List.Sum(List.Transform(DX,each _*_))*List.Sum(List.Transform(DY,each _*_)))
        in if Denominator=0 then 0 else Numerator/Denominator,
    Correlation = Table.FromRecords(List.Combine(List.Transform(CorrelationFeatures, (a)=>List.Transform(CorrelationFeatures, (b)=>[Attribute1=a,Attribute2=b,Pearson_r=Pearson(a,b)]))))
in
    [Cleaned=Cleaned, Audit=Audit, Correlation=Correlation, ReferenceDate=ReferenceDate,
     MedianIncome=MedianIncome, IncomeUpperFence=IncomeUpperFence]
