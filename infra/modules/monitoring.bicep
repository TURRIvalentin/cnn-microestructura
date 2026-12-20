// Log Analytics (daily cap) + workspace-based Application Insights + e-mail action group.

@description('Azure region.')
param location string

@description('Resource name prefix.')
param prefix string

@description('Alert e-mail (passed at deploy time, never committed).')
@secure()
param alertEmail string

@description('Daily ingestion cap in GB; ingestion stops for the day when reached.')
param dailyQuotaGb string = '0.15'

param tags object

resource workspace 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: 'log-${prefix}'
  location: location
  tags: tags
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
    workspaceCapping: {
      dailyQuotaGb: json(dailyQuotaGb)
    }
  }
}

resource insights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'appi-${prefix}'
  location: location
  tags: tags
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: workspace.id
    IngestionMode: 'LogAnalytics'
    DisableIpMasking: false
  }
}

resource actionGroup 'Microsoft.Insights/actionGroups@2023-01-01' = {
  name: 'ag-${prefix}'
  location: 'global'
  tags: tags
  properties: {
    groupShortName: 'dferrite'
    enabled: true
    emailReceivers: [
      {
        name: 'owner'
        emailAddress: alertEmail
        useCommonAlertSchema: true
      }
    ]
  }
}

output workspaceName string = workspace.name
output insightsName string = insights.name
output actionGroupId string = actionGroup.id
