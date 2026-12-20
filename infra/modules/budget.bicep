// Monthly cost budget on the resource group. It only SENDS E-MAILS: it never stops,
// scales down or deletes anything (ADR 0002). Amount and e-mail come from repository
// secrets at deploy time and are never committed.

@minValue(1)
param amount int

@secure()
param alertEmail string

@description('First day of the month the budget starts (yyyy-MM-01); kept when updating.')
param startDate string

var thresholds = [
  { name: 'actual50', value: 50, type: 'Actual' }
  { name: 'actual80', value: 80, type: 'Actual' }
  { name: 'actual100', value: 100, type: 'Actual' }
  { name: 'forecast100', value: 100, type: 'Forecasted' }
]

resource budget 'Microsoft.Consumption/budgets@2023-05-01' = {
  name: 'budget-dferrite'
  properties: {
    category: 'Cost'
    amount: amount
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: startDate
    }
    notifications: toObject(
      thresholds,
      t => t.name,
      t => {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: t.value
        thresholdType: t.type
        contactEmails: [
          alertEmail
        ]
      }
    )
  }
}
