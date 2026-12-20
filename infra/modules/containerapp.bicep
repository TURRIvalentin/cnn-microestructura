// Container Apps environment (Consumption only) + the API app + a daily request alert.
// The model is downloaded at start-up from Blob into memory and checked against
// deploy/model.lock.json (loaded here at build time). Values follow ADR 0002.

param location string
param prefix string
param tags object

@description('Image reference, e.g. <acr>.azurecr.io/dferrite-api:<git sha>.')
param image string
param registryServer string
param appIdentityId string
param appIdentityClientId string
param workspaceName string
param insightsName string
param keyVaultUri string
param modelsBlobEndpoint string
param actionGroupId string

@description('Origin of the demo page (CORS allowlist), without a trailing slash.')
param demoOrigin string
param demoEnabled bool = true

@description('Ingress IP allowlist (empty: open). Used for the optional Cloudflare lockdown.')
param ipSecurityRestrictions array = []

@description('Daily request count that triggers the alert e-mail.')
param dailyRequestAlert int = 50000

var lock = loadJsonContent('../../deploy/model.lock.json')

resource workspace 'Microsoft.OperationalInsights/workspaces@2022-10-01' existing = {
  name: workspaceName
}

resource insights 'Microsoft.Insights/components@2020-02-02' existing = {
  name: insightsName
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'cae-${prefix}'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: workspace.properties.customerId
        sharedKey: workspace.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: 'ca-${prefix}-api'
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${appIdentityId}': {}
    }
  }
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
        ipSecurityRestrictions: ipSecurityRestrictions
      }
      registries: [
        {
          server: registryServer
          identity: appIdentityId
        }
      ]
      secrets: [
        {
          name: 'api-keys'
          keyVaultUrl: '${keyVaultUri}secrets/api-keys'
          identity: appIdentityId
        }
        {
          name: 'appinsights-connection'
          value: insights.properties.ConnectionString
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: image
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: [
            { name: 'MODEL_BLOB_URL', value: '${modelsBlobEndpoint}models/${lock.version}' }
            { name: 'AZURE_CLIENT_ID', value: appIdentityClientId }
            { name: 'MODEL_SHA256_ONNX', value: lock.files['model.onnx'].sha256 }
            { name: 'MODEL_SHA256_HEAD', value: lock.files['head.npz'].sha256 }
            { name: 'MODEL_SHA256_META', value: lock.files['model.json'].sha256 }
            { name: 'API_KEYS', secretRef: 'api-keys' }
            { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', secretRef: 'appinsights-connection' }
            { name: 'DEMO_ENABLED', value: string(demoEnabled) }
            { name: 'CORS_ORIGINS', value: demoOrigin }
            { name: 'FORWARDED_HOPS', value: '1' }
            { name: 'DOCS_ENABLED', value: 'false' }
            { name: 'ONNX_THREADS', value: '1' }
            { name: 'MAX_CONCURRENT', value: '2' }
          ]
          probes: [
            {
              type: 'Liveness'
              tcpSocket: {
                port: 8000
              }
              initialDelaySeconds: 5
              periodSeconds: 15
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 2
              periodSeconds: 5
              failureThreshold: 3
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 2
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '10'
              }
            }
          }
        ]
      }
    }
  }
}

resource requestAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = {
  name: 'alert-${prefix}-requests'
  location: 'global'
  tags: tags
  properties: {
    description: 'More than ${dailyRequestAlert} requests in 24 h: possible flood (ADR 0002).'
    severity: 2
    enabled: true
    scopes: [
      app.id
    ]
    evaluationFrequency: 'PT1H'
    windowSize: 'P1D'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [
        {
          name: 'requests'
          criterionType: 'StaticThresholdCriterion'
          metricNamespace: 'Microsoft.App/containerApps'
          metricName: 'Requests'
          operator: 'GreaterThan'
          threshold: dailyRequestAlert
          timeAggregation: 'Total'
        }
      ]
    }
    actions: [
      {
        actionGroupId: actionGroupId
      }
    ]
  }
}

output name string = app.name
output fqdn string = app.properties.configuration.ingress.fqdn
